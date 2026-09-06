#!/usr/bin/env python3
"""
get_intervention_nc.py -- NC-style metrics under the -D prior-suppression
intervention, standalone (no empirical-prototype alignment involved -- see
get_intervention_alignment.py for that).

For each C_recollapse pair, applies ekc_trajectory_intervention.py's
Intervention A ("suppress_negative", late-recollapse-band window) to the s⁻
prompt and computes, per layer, at the readout position:

  NC3   cosine of the centered hidden state to the STATIC unembedding row
        W_U[a_div] / W_U[b_div] -- RESEARCH_LOG.md's directional-readout
        metric. Per-example; needs no class pooling.
  margin  naive logit-lens margin M(b-a) = (LN_f(h) @ W_U.T)[b] - [a] --
        the actual decision-relevant readout these NC metrics are meant to
        explain.
  NC4-style agreement  does sign(NC3_b - NC3_a) (the geometric call) match
        sign(margin) (the actual logit call)? Fraction of pairs agreeing,
        per layer.

True class-based NC1 (within/between class variance) is NOT computed here:
it needs multiple examples per token class to define a within-class spread,
and the C_recollapse subset (~37 pairs, each with its own distinct
gold_a/gold_b) is almost entirely singleton classes -- the same sparsity
that broke naive per-group prototypes earlier in this project. Reporting a
degenerate NC1 number here would be misleading rather than useful.

Usage::

    python scripts/get_intervention_nc.py \\
        --dataset hotpot --model_short qwen \\
        --tri_jsonl nc_out/qwen_hotpot_2k/tri_responses.jsonl \\
        --load_n_pairs 6000 \\
        --out_dir nc_out/qwen_hotpot_2k/intervention_nc
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
from typing import Any, Dict, List, Optional, Tuple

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
from evidence_knowledge_competition import (
    rebuild_triplet_with_explicit_gold_b,
    load_responses_from_jsonl,
)
from ekc_circuit_utils import (
    find_decoder_layers, find_lm_head, find_final_norm, tokenize_with_truncation,
)
from ekc_trajectory_intervention import (
    get_d_direction, TrajectoryHookContext, build_real_window,
)

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="NC-style metrics (NC3, logit-lens margin, NC4-agreement) "
                    "under the -D prior-suppression intervention")
    p.add_argument("--dataset", required=True,
                   choices=["hotpot", "2wikimultihop", "musique"])
    p.add_argument("--model_name", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--model_short", default="qwen")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--torch_dtype", default="bfloat16",
                   choices=["float16", "bfloat16", "float32"])
    p.add_argument("--ekc_root", default="outputs/ekc_matrix")
    p.add_argument("--traj_root", default="outputs/ekc_trajectory")
    p.add_argument("--scheme", default="mean", choices=["mean", "sum", "div"])
    p.add_argument("--tri_jsonl", required=True)
    p.add_argument("--load_n_pairs", type=int, default=6000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--window_mode", default="late_recollapse_band",
                   choices=["late_recollapse_band", "tau_down", "tau_down_to_end", "late_band"])
    p.add_argument("--late_recollapse_min_frac", type=float, default=0.75)
    p.add_argument("--lam", type=float, default=1.0)
    p.add_argument("--n_pairs_max", type=int, default=80)
    p.add_argument("--max_length", type=int, default=0)
    p.add_argument("--out_dir", default="")
    return p.parse_args()


def cell_name(short: str, dataset: str) -> str:
    return f"{short}_{dataset}"


class _NullCtx:
    def __enter__(self): return self
    def __exit__(self, *exc): return False


@torch.no_grad()
def capture_readout_states(model, tokenizer, prompt: str, max_length: int, device: str,
                            hook_ctx) -> Optional[np.ndarray]:
    full_t, P = tokenize_with_truncation(tokenizer, prompt, max_length, device)
    if P < 2:
        return None
    readout_pos = P - 1
    with hook_ctx:
        out = model(input_ids=full_t, output_hidden_states=True, use_cache=False)
    hs = out.hidden_states
    if not hs:
        return None
    H = torch.stack([h[0, readout_pos, :] for h in hs]).detach().to(torch.float32).cpu().numpy()
    del out, hs
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return H


def nc3_cosine_centered(
    H: np.ndarray, mu: np.ndarray, a_div: int, b_div: int, W_U: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Per-layer cosine of the centered hidden state to the static
    unembedding rows W_U[a_div]/W_U[b_div]. `mu` centers by the mean of this
    pair's own four captured conditions (pre/post/s+/s0) -- there's no
    single shared corpus to center against here, unlike
    get_intervention_alignment.py's corpus-wide mu_g."""
    L = H.shape[0]
    nc3_a = np.full(L, np.nan, dtype=np.float64)
    nc3_b = np.full(L, np.nan, dtype=np.float64)
    wa = W_U[a_div].astype(np.float64)
    wb = W_U[b_div].astype(np.float64)
    na = np.linalg.norm(wa)
    nb = np.linalg.norm(wb)
    for ell in range(L):
        h_c = H[ell].astype(np.float64) - mu[ell].astype(np.float64)
        nh = np.linalg.norm(h_c)
        if nh <= 0:
            continue
        if na > 0:
            nc3_a[ell] = float(np.dot(h_c, wa) / (nh * na))
        if nb > 0:
            nc3_b[ell] = float(np.dot(h_c, wb) / (nh * nb))
    return nc3_a, nc3_b


def logit_lens_margin(
    H: np.ndarray, a_div: int, b_div: int, ln_f, W_U_t: torch.Tensor, device: str,
) -> np.ndarray:
    """Naive logit-lens margin M(b-a) at every layer: apply the model's own
    final norm to each layer's readout state, then project through the real
    unembedding matrix."""
    L = H.shape[0]
    h_t = torch.tensor(H, dtype=torch.float32, device=device)
    margin = np.full(L, np.nan, dtype=np.float64)
    for ell in range(L):
        hn = ln_f(h_t[ell].unsqueeze(0).to(next(ln_f.parameters()).dtype)).to(torch.float32).squeeze(0)
        logits = hn @ W_U_t.t()
        margin[ell] = float((logits[b_div] - logits[a_div]).item())
    return margin


def main() -> None:
    args = parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    cell = cell_name(args.model_short, args.dataset)
    out_dir = args.out_dir or os.path.join("nc_out", cell, "intervention_nc")
    os.makedirs(out_dir, exist_ok=True)
    if args.max_length <= 0:
        args.max_length = _auto_max_length(args.dataset, args.model_name)

    traj_npz = os.path.join(args.traj_root, cell, "ekc_trajectory_per_pair.npz")
    if not os.path.isfile(traj_npz):
        raise SystemExit(f"Missing {traj_npz} -- run ekc_trajectory_analysis.py first.")
    tz = np.load(traj_npz, allow_pickle=True)
    traj_ids = np.asarray(tz["ids"], dtype=object)
    sub_group = np.asarray(tz[f"{args.scheme}_sub_group"], dtype=object)
    tau_down_arr = np.asarray(tz[f"{args.scheme}_tau_down"], dtype=np.int32)
    crec_ids = [str(traj_ids[i]) for i in range(len(traj_ids))
                if str(sub_group[i]) == "C_recollapse" and tau_down_arr[i] >= 0]
    tau_down_map = {str(traj_ids[i]): int(tau_down_arr[i]) for i in range(len(traj_ids))}
    print(f"C_recollapse (scheme={args.scheme}): {len(crec_ids)} candidates")
    if not crec_ids:
        raise SystemExit("No C_recollapse pairs found.")

    responses = load_responses_from_jsonl(args.tri_jsonl)
    print(f"Loading {args.load_n_pairs} raw samples ({args.dataset})...")
    base_raw = load_samples(args.dataset, args.load_n_pairs, args.seed, short_answer_max_words=5)
    raw_by_id = {str(r["id"]): r for r in base_raw}

    targets: List[Tuple[str, Dict[str, Any], int]] = []
    for sid in crec_ids:
        resp = responses.get(sid)
        raw = raw_by_id.get(sid)
        if resp is None or raw is None:
            continue
        gb = (resp.get("gold_b") or "").strip()
        if not gb:
            continue
        trip = rebuild_triplet_with_explicit_gold_b(raw, gb)
        if trip is None:
            continue
        targets.append((sid, trip, tau_down_map[sid]))
    rng = random.Random(args.seed)
    rng.shuffle(targets)
    if args.n_pairs_max > 0 and len(targets) > args.n_pairs_max:
        targets = targets[: args.n_pairs_max]
    print(f"  usable C_recollapse pairs: {len(targets)}")
    if not targets:
        raise SystemExit("No usable pairs after filtering.")

    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16,
             "float32": torch.float32}[args.torch_dtype]
    print(f"Loading model: {args.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name, torch_dtype=dtype, device_map=args.device,
        attn_implementation="eager", trust_remote_code=True,
    )
    model.eval()
    n_layers = len(find_decoder_layers(model))
    W_U = find_lm_head(model).weight.detach().to(torch.float32).cpu().numpy()
    W_U_t = find_lm_head(model).weight.detach().to(torch.float32).to(args.device)
    ln_f = find_final_norm(model)
    print(f"  n_layers = {n_layers}")

    ids_used: List[str] = []
    nc3_a_by_cond = {c: [] for c in ("s_minus_pre", "s_minus_post", "s_plus_pre", "s_null_pre")}
    nc3_b_by_cond = {c: [] for c in ("s_minus_pre", "s_minus_post", "s_plus_pre", "s_null_pre")}
    margin_by_cond = {c: [] for c in ("s_minus_pre", "s_minus_post", "s_plus_pre", "s_null_pre")}
    windows: List[List[int]] = []

    for sid, trip, tau_down in tqdm(targets, desc="intervention_nc"):
        prompt = trip["s_minus"]["prompt"]
        d_info = get_d_direction(tokenizer, model, trip["gold_a"], trip["gold_b"])
        if d_info is None:
            continue
        d_dir, a_div, b_div = d_info

        W = build_real_window(
            tau_down, n_layers, mode=args.window_mode,
            late_recollapse_min_frac=args.late_recollapse_min_frac,
        )
        full_t, P = tokenize_with_truncation(tokenizer, prompt, args.max_length, args.device)
        target_pos = P - 1
        hook_ctx = TrajectoryHookContext(
            model, target_pos=target_pos, target_layers=W,
            d_dir=d_dir, mode="suppress_negative", lam=args.lam,
        )

        H_pre   = capture_readout_states(model, tokenizer, prompt, args.max_length, args.device, _NullCtx())
        H_post  = capture_readout_states(model, tokenizer, prompt, args.max_length, args.device, hook_ctx)
        H_splus = capture_readout_states(model, tokenizer, trip["s_plus"]["prompt"],
                                          args.max_length, args.device, _NullCtx())
        H_snull = capture_readout_states(model, tokenizer, trip["s_null"]["prompt"],
                                          args.max_length, args.device, _NullCtx())
        if H_pre is None or H_post is None or H_splus is None or H_snull is None:
            continue

        # center each condition by the mean of this pair's own four captures
        # (a per-pair analogue of the corpus-wide centering used elsewhere;
        # there's no single shared corpus here, only these four conditions).
        mu = np.mean([H_pre, H_post, H_splus, H_snull], axis=0)

        H_by_cond = {"s_minus_pre": H_pre, "s_minus_post": H_post,
                     "s_plus_pre": H_splus, "s_null_pre": H_snull}
        for cond, H in H_by_cond.items():
            n3a, n3b = nc3_cosine_centered(H, mu, a_div, b_div, W_U)
            m = logit_lens_margin(H, a_div, b_div, ln_f, W_U_t, args.device)
            nc3_a_by_cond[cond].append(n3a)
            nc3_b_by_cond[cond].append(n3b)
            margin_by_cond[cond].append(m)

        ids_used.append(sid)
        windows.append(W)

    if not ids_used:
        raise SystemExit("No pairs produced usable captures.")

    for cond in nc3_a_by_cond:
        nc3_a_by_cond[cond] = np.stack(nc3_a_by_cond[cond])
        nc3_b_by_cond[cond] = np.stack(nc3_b_by_cond[cond])
        margin_by_cond[cond] = np.stack(margin_by_cond[cond])
    N, L = nc3_a_by_cond["s_minus_pre"].shape
    print(f"Captured {N} pairs, L={L} layers")

    def _col_mean_sem(v: np.ndarray) -> Tuple[float, float]:
        v = v[np.isfinite(v)]
        if v.size == 0:
            return float("nan"), float("nan")
        if v.size == 1:
            return float(v[0]), float("nan")
        return float(v.mean()), float(v.std(ddof=1) / np.sqrt(v.size))

    rows = []
    for ell in range(L):
        row: Dict[str, Any] = {"layer": ell}
        for cond in nc3_a_by_cond:
            A = nc3_a_by_cond[cond][:, ell]
            B = nc3_b_by_cond[cond][:, ell]
            M = margin_by_cond[cond][:, ell]
            am, asem = _col_mean_sem(A)
            bm, bsem = _col_mean_sem(B)
            mm, msem = _col_mean_sem(M)
            row[f"nc3_a_{cond}"] = am; row[f"nc3_a_{cond}_sem"] = asem
            row[f"nc3_b_{cond}"] = bm; row[f"nc3_b_{cond}_sem"] = bsem
            gap = A - B
            row[f"nc3_gap_{cond}"] = float(np.nanmean(gap)) if np.isfinite(gap).any() else float("nan")
            row[f"margin_{cond}"] = mm; row[f"margin_{cond}_sem"] = msem
            geo_pref = np.sign(B - A)
            act_pref = np.sign(M)
            valid = np.isfinite(geo_pref) & np.isfinite(act_pref) & (act_pref != 0)
            row[f"nc4_agree_{cond}"] = (
                float(np.mean(geo_pref[valid] == act_pref[valid])) if valid.any() else float("nan")
            )
        rows.append(row)

    csv_path = os.path.join(out_dir, "intervention_nc_per_layer.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"Wrote {csv_path}")

    np.savez_compressed(
        os.path.join(out_dir, "intervention_nc_per_pair.npz"),
        ids=np.array(ids_used, dtype=object),
        **{f"nc3_a_{c}": v for c, v in nc3_a_by_cond.items()},
        **{f"nc3_b_{c}": v for c, v in nc3_b_by_cond.items()},
        **{f"margin_{c}": v for c, v in margin_by_cond.items()},
        windows=np.array([str(w) for w in windows], dtype=object),
    )

    summary = {
        "dataset": args.dataset, "scheme": args.scheme,
        "window_mode": args.window_mode, "lam": args.lam,
        "n_pairs": N, "n_layers": L,
        "note": "True class-based NC1 not computed -- see module docstring.",
        "final_layer": {
            cond: {"nc3_a": rows[-1][f"nc3_a_{cond}"],
                   "nc3_b": rows[-1][f"nc3_b_{cond}"],
                   "nc3_gap": rows[-1][f"nc3_gap_{cond}"],
                   "margin": rows[-1][f"margin_{cond}"],
                   "nc4_agree": rows[-1][f"nc4_agree_{cond}"]}
            for cond in nc3_a_by_cond
        },
    }
    json_path = os.path.join(out_dir, "intervention_nc_summary.json")
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Wrote {json_path}")

    if HAS_MPL:
        fig, axes = plt.subplots(2, 3, figsize=(16.5, 8.6), sharex=True)
        colors = {"s_minus_pre": "#B1483C", "s_minus_post": "#2CA02C",
                  "s_plus_pre": "#2F5AA8", "s_null_pre": "#7A8296"}
        labels = {"s_minus_pre": "s⁻ (no intervention)",
                  "s_minus_post": "s⁻ + −D suppression",
                  "s_plus_pre": "s⁺ (no intervention)",
                  "s_null_pre": "s₀ (no intervention)"}
        Lx = [r["layer"] for r in rows]

        panels = [
            (axes[0, 0], "nc3_a", True, "cosine to W_U[a_div]", "NC3 to a"),
            (axes[0, 1], "nc3_b", True, "cosine to W_U[b_div]", "NC3 to b"),
            (axes[0, 2], "nc3_gap", False, "NC3_a − NC3_b", "NC3 gap"),
            (axes[1, 0], "margin", True, "M(b−a), naive logit lens", "Logit-lens margin"),
            (axes[1, 1], "nc4_agree", False, "fraction agree", "NC4-style: geometric ↔ actual preference"),
        ]
        for ax, key, has_sem, ylab, title in panels:
            for cond in nc3_a_by_cond:
                m = np.array([r[f"{key}_{cond}"] for r in rows], dtype=float)
                ax.plot(Lx, m, label=labels[cond], color=colors[cond])
                if has_sem:
                    s = np.array([r[f"{key}_{cond}_sem"] for r in rows], dtype=float)
                    ax.fill_between(Lx, m - s, m + s, alpha=0.15, color=colors[cond])
            ax.axhline(0 if key != "nc4_agree" else 0.5, lw=0.8, color="k", alpha=0.4)
            ax.set_xlabel("layer"); ax.set_ylabel(ylab, fontsize=9); ax.set_title(title, fontsize=11)
        axes[0, 0].legend(fontsize=7, loc="upper left")
        axes[1, 2].axis("off")

        fig.suptitle(f"{cell}  C_recollapse (n={N})  −D prior-suppression, NC metrics only "
                     f"[{args.window_mode}, λ={args.lam}]", fontweight="bold", fontsize=13)
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        fig_path = os.path.join(out_dir, "fig_intervention_nc.png")
        fig.savefig(fig_path, dpi=150)
        plt.close(fig)
        print(f"Wrote {fig_path}")

    print()
    r = rows[-1]
    for cond in nc3_a_by_cond:
        print(f"Final layer {cond:>13}: NC3 a={r[f'nc3_a_{cond}']:.4f} b={r[f'nc3_b_{cond}']:.4f} "
              f"gap={r[f'nc3_gap_{cond}']:+.4f}  margin={r[f'margin_{cond}']:+.3f}  "
              f"NC4-agree={r[f'nc4_agree_{cond}']:.2%}")


if __name__ == "__main__":
    main()
