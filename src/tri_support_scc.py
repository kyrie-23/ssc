"""
tri_support_scc.py

Stage-0 SSC tri-support run. It builds s+/s-/s0 prompts, greedily decodes the
three conditions, classifies F_N / C / O behavior, and writes the cached
tri_support_per_pair.jsonl consumed by the downstream EKC/SSC stages.
"""

from __future__ import annotations

import argparse
import json
import os
import random
from typing import Any, Dict

import numpy as np
import torch

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False


def _json_default(x: Any) -> Any:
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    return str(x)


def plot_summary(results: Dict[str, Any], out_path: str, title: str) -> None:
    if not HAS_MPL:
        return
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))

    conds = ["S+", "S-", "S0"]
    colors = ["#4CAF50", "#F44336", "#FF9800"]

    ax = axes[0]
    rho = results.get("mean_rho_sup", {})
    vals = [rho.get("s_plus", 0.0), rho.get("s_minus", 0.0), rho.get("s_null", 0.0)]
    ax.bar(conds, vals, color=colors, width=0.5)
    ax.set_title("mean rho_sup")
    ax.grid(True, axis="y", alpha=0.25)

    ax = axes[1]
    t1 = results.get("table1", {})
    keys = ["q_plus", "F_N", "C", "O"]
    vals = [t1.get(k, 0.0) for k in keys]
    ax.bar(keys, vals, color=["#607D8B", "#4CAF50", "#F44336", "#9E9E9E"], width=0.55)
    ax.set_ylim(0, max(1.0, max(vals) * 1.15 if vals else 1.0))
    ax.set_title("Q-conditional behavior")
    ax.grid(True, axis="y", alpha=0.25)

    ax = axes[2]
    sc = results.get("s0_state_counts_given_flip", {})
    pie_vals = [sc.get("neutral", 0), sc.get("anchor_a", 0), sc.get("anchor_b", 0)]
    if sum(pie_vals) > 0:
        ax.pie(
            pie_vals,
            labels=["neutral", "anchor_a", "anchor_b"],
            colors=["#4CAF50", "#2196F3", "#F44336"],
            autopct="%1.1f%%",
            startangle=90,
        )
    else:
        ax.text(0.5, 0.5, "No flips", ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
    ax.set_title("S0 state | flip")

    plt.suptitle(
        f"{title}  n_aligned={results.get('n_aligned', '?')}  "
        f"flip={results.get('flip_rate', 0):.3f}  "
        f"ideal={results.get('ideal_scc_rate', 0):.3f}",
        fontsize=10,
        fontweight="bold",
    )
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Tri-support SSC cache builder")
    p.add_argument("--model_name", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--model_short", default="")
    p.add_argument("--device", default="cuda")
    p.add_argument("--torch_dtype", default="bfloat16",
                   choices=["float16", "bfloat16", "float32"])
    p.add_argument("--dataset", default="hotpot",
                   choices=["hotpot", "2wikimultihop", "musique",
                            "counterfact", "knowledge_conflict"])
    p.add_argument("--dataset_path", default="")
    p.add_argument("--dataset_config", default="distractor")
    p.add_argument("--n_pairs", type=int, default=500)
    p.add_argument("--max_length", type=int, default=0)
    p.add_argument("--max_new_tokens", type=int, default=48)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out_dir", default="outputs/tri_support_matrix")
    return p.parse_args()


def _auto_max_length(dataset: str) -> int:
    return {
        "counterfact": 2048,
        "knowledge_conflict": 2048,
        "hotpot": 4096,
        "2wikimultihop": 4096,
        "musique": 6144,
    }.get(dataset, 4096)


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if args.max_length <= 0:
        args.max_length = _auto_max_length(args.dataset)
        print(f"[auto] max_length={args.max_length} dataset={args.dataset}")

    model_short = args.model_short or args.model_name.split("/")[-1].lower()[:8]
    out_dir = os.path.join(args.out_dir, f"{model_short}_{args.dataset}")
    os.makedirs(out_dir, exist_ok=True)

    dtype = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[args.torch_dtype]

    from transformers import AutoModelForCausalLM, AutoTokenizer
    print(f"Loading model: {args.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype=dtype,
        device_map=args.device,
        attn_implementation="eager",
        trust_remote_code=True,
    )
    model.eval()

    from multihop_data_loader import load_samples
    print(f"Loading {args.n_pairs} samples ({args.dataset}) ...")
    base_raw = load_samples(
        args.dataset,
        args.n_pairs,
        args.seed,
        short_answer_max_words=5,
        dataset_path=args.dataset_path or None,
        dataset_config=args.dataset_config,
    )
    print(f"  loaded={len(base_raw)}")

    from hotpot_support_experiment import run_tri_support_experiment
    eval_args = argparse.Namespace(
        device=args.device,
        max_new_tokens=args.max_new_tokens,
        max_length=args.max_length,
    )
    results = run_tri_support_experiment(
        model=model,
        tokenizer=tokenizer,
        base_raw=base_raw,
        args=eval_args,
    )

    plot_summary(results, os.path.join(out_dir, "fig_tri_support.png"),
                 f"{model_short}/{args.dataset}")

    exclude = {"sample_type_map", "sample_behavior_map", "per_pair"}
    summary = {k: v for k, v in results.items() if k not in exclude}
    summary.update({"model": args.model_name, "model_short": model_short,
                    "dataset": args.dataset})
    summary_path = os.path.join(out_dir, "tri_support_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=_json_default)
    print(f"Saved: {summary_path}")

    construction = results.get("construction", {})
    if construction:
        construction_path = os.path.join(out_dir, "tri_support_construction.json")
        with open(construction_path, "w", encoding="utf-8") as f:
            json.dump({"model": args.model_name, "dataset": args.dataset,
                       **construction}, f, indent=2, default=_json_default)
        print(f"Saved: {construction_path}")

    behavior_map = results.get("sample_behavior_map", {})
    type_map = results.get("sample_type_map", {})
    per_pair_path = os.path.join(out_dir, "tri_support_per_pair.jsonl")
    with open(per_pair_path, "w", encoding="utf-8") as f:
        for sid, beh in behavior_map.items():
            rec = {"id": sid, "attn_type": type_map.get(sid, ""), **beh}
            f.write(json.dumps(rec, default=_json_default) + "\n")
    print(f"Saved: {per_pair_path}")

    t1 = results.get("table1", {})
    print(
        f"Done {model_short}/{args.dataset}: "
        f"n_aligned={results.get('n_aligned')} "
        f"q_plus={t1.get('q_plus', float('nan')):.3f} "
        f"F_N={t1.get('F_N', float('nan')):.3f} "
        f"C={t1.get('C', float('nan')):.3f} "
        f"O={t1.get('O', float('nan')):.3f}"
    )


if __name__ == "__main__":
    main()
