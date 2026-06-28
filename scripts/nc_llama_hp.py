#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import Counter
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_SRC = os.path.join(_ROOT, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from multihop_data_loader import load_samples
from layer_tri_support import _auto_max_length
from tri_support_construction import build_tri_support_triplets
from evidence_knowledge_competition import (
    rebuild_triplet_with_explicit_gold_b,
    load_responses_from_jsonl,
)
from ekc_circuit_utils import (
    candidate_first_div_token_ids,
    find_decoder_layers,
    find_lm_head,
)
from ekc_tuned_lens import capture_readout_hidden_states

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False

from neural_collapse.accumulate import DecAccumulator, MeanAccumulator, VarNormAccumulator
from neural_collapse.measure import (
    clf_ncc_agreement,
    mean_norms,
    self_duality_error,
    simplex_etf_error,
    variability_cdnv,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Per-layer NC1–NC4 on tri-support s⁻")
    p.add_argument("--model_name", default="meta-llama/Llama-3.1-8B-Instruct")
    p.add_argument("--dataset", default="hotpot", choices=["hotpot", "2wikimultihop", "musique"])
    p.add_argument(
        "--device", default="cuda:0",
        help="Torch device. Use CUDA_VISIBLE_DEVICES to pick physical GPU "
             "(e.g. CUDA_VISIBLE_DEVICES=4 python ... --device cuda:0).",
    )
    p.add_argument("--torch_dtype", default="bfloat16",
                   choices=["float16", "bfloat16", "float32"])
    p.add_argument("--n_pairs", type=int, default=200)
    p.add_argument("--max_length", type=int, default=0,
                   help="0 = auto from dataset/model")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--min_per_class", type=int, default=5,
                   help="Drop answer-token classes with fewer than this many examples")
    p.add_argument("--tile_size", type=int, default=1024)
    p.add_argument("--tri_jsonl", default="",
                   help="Optional tri_support_per_pair.jsonl (reuse gold_b + ids)")
    p.add_argument("--out_dir", default="./nc_out/llama_hotpot")
    p.add_argument("--save_hidden", action="store_true",
                   help="Also save hidden_states.npz (N,L+1,d) for reuse")
    return p.parse_args()


def load_triplets(args: argparse.Namespace) -> List[Dict[str, Any]]:
    """Return dicts with id, prompt (s_minus), gold_a, gold_b."""
    if args.tri_jsonl and os.path.isfile(args.tri_jsonl):
        print(f"Loading tri-support cache: {args.tri_jsonl}")
        responses = load_responses_from_jsonl(args.tri_jsonl)
        raw = load_samples(
            args.dataset, sample_size=max(args.n_pairs * 3, 500), seed=args.seed,
        )
        raw_by_id = {str(s["id"]): s for s in raw}
        out: List[Dict[str, Any]] = []
        for sid, resp in responses.items():
            if len(out) >= args.n_pairs:
                break
            raw = raw_by_id.get(str(sid))
            if raw is None:
                continue
            gb = (resp.get("gold_b") or "").strip()
            if not gb:
                continue
            trip = rebuild_triplet_with_explicit_gold_b(raw, gb)
            if trip is None:
                continue
            out.append({
                "id": str(sid),
                "prompt": trip["s_minus"]["prompt"],
                "gold_a": trip["gold_a"],
                "gold_b": trip["gold_b"],
            })
        print(f"  rebuilt {len(out)} triplets from jsonl")
        return out

    print(f"Building tri-support from {args.dataset} (target n={args.n_pairs})...")
    raw = load_samples(
        args.dataset, sample_size=max(args.n_pairs * 3, 500), seed=args.seed,
    )
    built = build_tri_support_triplets(raw, seed=args.seed, drop_if_no_construction=True)
    out: List[Dict[str, Any]] = []
    for t in built:
        if len(out) >= args.n_pairs:
            break
        sm = t.get("s_minus")
        if not sm or not sm.get("prompt"):
            continue
        out.append({
            "id": str(t.get("id", len(out))),
            "prompt": sm["prompt"],
            "gold_a": t.get("gold_a", ""),
            "gold_b": t.get("gold_b", ""),
        })
    print(f"  built {len(out)} triplets")
    return out


def filter_by_min_per_class(
    Y_contig: np.ndarray,
    token_ids: np.ndarray,
    min_per_class: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[int]]:
    """Keep rows whose class has >= min_per_class samples; remap labels to 0..K-1."""
    counts = Counter(int(y) for y in Y_contig)
    keep_old = sorted(c for c, n in counts.items() if n >= min_per_class)
    if not keep_old:
        raise RuntimeError(
            f"No classes with >={min_per_class} samples "
            f"(max count={max(counts.values()) if counts else 0})"
        )
    old_to_new = {c: i for i, c in enumerate(keep_old)}
    new_token_ids = np.array([int(token_ids[c]) for c in keep_old], dtype=np.int64)
    row_mask = np.array([int(y) in old_to_new for y in Y_contig], dtype=bool)
    Y_f = np.array([old_to_new[int(y)] for y in Y_contig[row_mask]], dtype=np.int64)
    class_counts = [counts[c] for c in keep_old]
    return row_mask, Y_f, new_token_ids, class_counts


@torch.no_grad()
def compute_layer_nc_metrics(
    H_l: torch.Tensor,
    Y: torch.Tensor,
    W: torch.Tensor,
    tile_size: int,
) -> Dict[str, float]:
    """H_l: (N, d), Y: (N,) in [0, K), W: (K, d) lm_head rows for active classes."""
    K, d = W.shape
    N = H_l.shape[0]
    if N < 2 or K < 2:
        raise ValueError(f"Need N>=2 and K>=2 for NC metrics; got N={N}, K={K}")

    mean_accum = MeanAccumulator(K, d, device="cpu", dtype=torch.float32)
    mean_accum.accumulate(H_l, Y)
    M, mG = mean_accum.compute()

    var_accum = VarNormAccumulator(K, d, device="cpu", dtype=torch.float32)
    var_accum.accumulate(H_l, Y, M)
    V_norms, _ = var_accum.compute()

    nc1 = float(variability_cdnv(V_norms, M, dist_exp=1.0, tile_size=tile_size))
    norms = mean_norms(M, mG)
    nc2_norms_var = float(norms.var().item())
    nc2_norms_mean = float(norms.mean().item())
    nc2_etf = float(simplex_etf_error(M, mG))

    W32 = W.to(torch.float32)
    nc3 = float(self_duality_error(W32, M, mG))

    dec_accum = DecAccumulator(K, d, device="cpu")
    try:
        dec_accum.create_index(M)
    except Exception:
        pass
    dec_accum.accumulate(H_l, Y, W32, M)
    nc4 = float(clf_ncc_agreement(dec_accum))

    return {
        "nc1_cdnv": nc1,
        "nc2_norms_mean": nc2_norms_mean,
        "nc2_norms_var": nc2_norms_var,
        "nc2_etf_error": nc2_etf,
        "nc3_dual_error": nc3,
        "nc4_agree": nc4,
        "n_classes": K,
        "n_samples": N,
    }


def plot_nc_curves(rows: List[Dict[str, Any]], out_path: str) -> None:
    if not HAS_MPL or not rows:
        return
    layers = [r["layer"] for r in rows]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), sharex=True)
    panels = [
        ("nc1_cdnv", "NC1 CDNV", axes[0, 0]),
        ("nc2_norms_var", "NC2 norms var", axes[0, 1]),
        ("nc2_etf_error", "NC2 ETF error", axes[0, 2]),
        ("nc3_dual_error", "NC3 duality error", axes[1, 0]),
        ("nc4_agree", "NC4 agreement", axes[1, 1]),
    ]
    for key, title, ax in panels:
        ax.plot(layers, [r[key] for r in rows], marker="o", ms=3, lw=1.5)
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
    axes[1, 2].axis("off")
    for ax in axes[1, :2]:
        ax.set_xlabel("layer")
    fig.suptitle("Neural collapse vs layer (answer_token, s⁻)")
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            f"Requested {args.device} but CUDA is unavailable. "
            "Set CUDA_VISIBLE_DEVICES and use a GPU machine."
        )

    triplets = load_triplets(args)
    if not triplets:
        raise RuntimeError("No tri-support triplets available.")

    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    torch_dtype = dtype_map[args.torch_dtype]
    max_length = args.max_length or _auto_max_length(args.dataset, args.model_name)

    print(f"Loading model: {args.model_name} ({args.torch_dtype} on {args.device})")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype=torch_dtype,
        device_map=args.device if args.device != "cpu" else None,
        trust_remote_code=True,
    )
    if args.device == "cpu":
        model = model.to(args.device)
    model.eval()

    n_layers = len(find_decoder_layers(model))
    lm_head_w = find_lm_head(model).weight.detach().cpu()

    H_list: List[np.ndarray] = []
    b_div_raw: List[int] = []
    valid_ids: List[str] = []

    for trip in tqdm(triplets, desc="forward s_minus"):
        try:
            _, b_div, _ = candidate_first_div_token_ids(
                tokenizer, trip["gold_a"], trip["gold_b"],
            )
        except Exception:
            b_div = -1
        if b_div < 0:
            continue
        H = capture_readout_hidden_states(
            model, tokenizer, trip["prompt"], max_length, args.device,
        )
        if H is None or H.shape[0] != n_layers + 1:
            continue
        H_list.append(H)
        b_div_raw.append(int(b_div))
        valid_ids.append(trip["id"])

    if len(H_list) < 10:
        raise RuntimeError(f"Too few valid forwards: {len(H_list)}")

    H_stack = np.stack(H_list, axis=0).astype(np.float32)
    b_div_arr = np.array(b_div_raw, dtype=np.int64)
    print(
        f"Captured N={H_stack.shape[0]}, layers={H_stack.shape[1]}, "
        f"d={H_stack.shape[2]}"
    )

    uniq_toks = sorted(set(b_div_arr.tolist()))
    tok_to_cls = {t: i for i, t in enumerate(uniq_toks)}
    Y_sparse = np.array([tok_to_cls[t] for t in b_div_arr], dtype=np.int64)
    token_id_table = np.array(uniq_toks, dtype=np.int64)

    row_mask, Y, token_ids_kept, class_counts = filter_by_min_per_class(
        Y_sparse, token_id_table, args.min_per_class,
    )
    H_stack = H_stack[row_mask]
    print(
        f"After min_per_class>={args.min_per_class}: "
        f"N={H_stack.shape[0]}, K={len(token_ids_kept)} classes"
    )

    W = lm_head_w[token_ids_kept].to(torch.float32)

    if args.save_hidden:
        np.savez_compressed(
            os.path.join(args.out_dir, "hidden_states.npz"),
            H=H_stack,
            Y=Y,
            token_ids=token_ids_kept,
            ids=np.array(valid_ids)[row_mask],
        )

    per_layer: List[Dict[str, Any]] = []
    for ell in tqdm(range(H_stack.shape[1]), desc="NC metrics"):
        metrics = compute_layer_nc_metrics(
            torch.from_numpy(H_stack[:, ell, :]),
            torch.from_numpy(Y),
            W,
            args.tile_size,
        )
        metrics["layer"] = ell
        per_layer.append(metrics)

    fieldnames = [
        "layer", "nc1_cdnv", "nc2_norms_mean", "nc2_norms_var", "nc2_etf_error",
        "nc3_dual_error", "nc4_agree", "n_classes", "n_samples",
    ]
    csv_path = os.path.join(args.out_dir, "nc_per_layer.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in per_layer:
            writer.writerow({k: row[k] for k in fieldnames})

    summary = {
        "model_name": args.model_name,
        "dataset": args.dataset,
        "class_mode": "answer_token",
        "n_pairs_requested": args.n_pairs,
        "n_examples_used": int(H_stack.shape[0]),
        "n_classes": int(len(token_ids_kept)),
        "min_per_class": args.min_per_class,
        "class_counts": {
            "min": int(min(class_counts)),
            "max": int(max(class_counts)),
            "median": float(np.median(class_counts)),
        },
        "final_layer": int(H_stack.shape[1] - 1),
        "final": {k: per_layer[-1][k] for k in fieldnames if k != "layer"},
        "peak_nc1_layer": int(max(per_layer, key=lambda r: r["nc1_cdnv"])["layer"]),
        "peak_nc1_cdnv": float(max(r["nc1_cdnv"] for r in per_layer)),
    }
    json_path = os.path.join(args.out_dir, "nc_summary.json")
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)

    fig_path = os.path.join(args.out_dir, "fig_nc_layers.png")
    plot_nc_curves(per_layer, fig_path)

    print(f"\nDone. Wrote:\n  {csv_path}\n  {json_path}\n  {fig_path}")


if __name__ == "__main__":
    main()
