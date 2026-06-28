#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import json
import math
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
from neural_collapse.kernels import kernel_grid, log_kernel, riesz_kernel
from neural_collapse.measure import (
    clf_ncc_agreement,
    distance_norms,
    interference_grid,
    mean_norms,
    self_duality_error,
    similarities,
    simplex_etf_error,
    variability_cdnv,
)
from neural_collapse.util import symm_reduce

# CSV column order (linguistic-collapse analyze.py naming where applicable)
METRIC_FIELDS = [
    "nc1_cdnv",
    "norms_mean", "norms_var", "norms_log_mean", "norms_log_var",
    "nc2_etf_error", "interfere_mean", "interfere_var",
    "log_kern_mean", "log_kern_var",
    "nc3_dual_error", "simdot_mean", "simdot_var",
    "simcos_mean", "simcos_var", "dists_mean", "dists_var",
    "nc4_agree", "nc4_hits", "nc4_misses",
    "n_classes", "n_samples",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Per-layer full NC suite (linguistic-collapse metrics)",
    )
    p.add_argument("--model_name", default="meta-llama/Llama-3.1-8B-Instruct")
    p.add_argument("--dataset", default="hotpot", choices=["hotpot", "2wikimultihop", "musique"])
    p.add_argument(
        "--device", default="cuda:0",
        help="Torch device. Use CUDA_VISIBLE_DEVICES to pick physical GPU.",
    )
    p.add_argument("--torch_dtype", default="bfloat16",
                   choices=["float16", "bfloat16", "float32"])
    p.add_argument("--n_pairs", type=int, default=200)
    p.add_argument("--max_length", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--min_per_class", type=int, default=5)
    p.add_argument("--tile_size", type=int, default=1024)
    p.add_argument(
        "--kernel", default="log", choices=["log", "riesz", "both"],
        help="GNC2 kernel: log (default, matches -kern log) or riesz or both",
    )
    p.add_argument("--tri_jsonl", default="")
    p.add_argument("--out_dir", default="./nc_out/llama_hotpot")
    p.add_argument("--save_hidden", action="store_true")
    return p.parse_args()


def load_triplets(args: argparse.Namespace) -> List[Dict[str, Any]]:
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


def _tensor_mean_var(x: torch.Tensor) -> Tuple[float, float]:
    return float(x.mean().item()), float(x.var().item())


def _triu_mean_var(grid: torch.Tensor) -> Tuple[float, float]:
    """Upper-triangle mean/var (matches lib/statistics.triu_stats)."""
    mean = symm_reduce(grid)
    var = symm_reduce(grid, lambda row: ((row - mean) ** 2).sum())
    return float(mean.item()), float(var.item())


def _vector_metric_stats(vec: torch.Tensor) -> Tuple[float, float]:
    return _tensor_mean_var(vec)


@torch.no_grad()
def compute_layer_nc_metrics(
    H_l: torch.Tensor,
    Y: torch.Tensor,
    W: torch.Tensor,
    tile_size: int,
    kernel_mode: str,
) -> Dict[str, float]:
    """Full linguistic-collapse metric suite for one layer."""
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

    # NC1 (-snr): CDNV with dist_exp=2 as in analyze.py
    nc1 = float(variability_cdnv(V_norms, M, dist_exp=2.0, tile_size=tile_size))

    # GNC2 / NC2 norms (-nor)
    norms = mean_norms(M, mG)
    norms_mean, norms_var = _vector_metric_stats(norms)
    norms_log = mean_norms(M, mG, [torch.log])
    norms_log_mean, norms_log_var = _vector_metric_stats(norms_log)

    # NC2 interference (-etf)
    etf = float(simplex_etf_error(M, mG))
    intf_grid = interference_grid(M, mG)
    intf_mean, intf_var = _triu_mean_var(intf_grid)

    # GNC2 kernel (-kern log / riesz)
    log_grid = kernel_grid(M, mG, log_kernel, tile_size)
    log_kern_mean, log_kern_var = _triu_mean_var(log_grid)
    riesz_kern_mean, riesz_kern_var = float("nan"), float("nan")
    if kernel_mode in ("riesz", "both"):
        riesz_grid = kernel_grid(M, mG, riesz_kernel, tile_size)
        riesz_kern_mean, riesz_kern_var = _triu_mean_var(riesz_grid)

    # NC3 duality (-dual)
    W32 = W.to(torch.float32)
    dual = float(self_duality_error(W32, M, mG))
    simdot_mean, simdot_var = _vector_metric_stats(similarities(W32, M, mG))
    simcos_mean, simcos_var = _vector_metric_stats(similarities(W32, M, mG, cos=True))
    dists_mean, dists_var = _vector_metric_stats(distance_norms(W32, M, mG))

    # NC4 agreement (-decs)
    dec_accum = DecAccumulator(K, d, device="cpu")
    try:
        dec_accum.create_index(M)
    except Exception:
        pass
    dec_accum.accumulate(H_l, Y, W32, M)
    nc4_agree = float(clf_ncc_agreement(dec_accum))
    nc4_hits = float(dec_accum.totals.sum().item())
    nc4_misses = float((dec_accum.ns_samples - dec_accum.totals).sum().item())

    out: Dict[str, float] = {
        "nc1_cdnv": nc1,
        "norms_mean": norms_mean,
        "norms_var": norms_var,
        "norms_log_mean": norms_log_mean,
        "norms_log_var": norms_log_var,
        "nc2_etf_error": etf,
        "interfere_mean": intf_mean,
        "interfere_var": intf_var,
        "log_kern_mean": log_kern_mean,
        "log_kern_var": log_kern_var,
        "nc3_dual_error": dual,
        "simdot_mean": simdot_mean,
        "simdot_var": simdot_var,
        "simcos_mean": simcos_mean,
        "simcos_var": simcos_var,
        "dists_mean": dists_mean,
        "dists_var": dists_var,
        "nc4_agree": nc4_agree,
        "nc4_hits": nc4_hits,
        "nc4_misses": nc4_misses,
        "n_classes": float(K),
        "n_samples": float(N),
    }
    if kernel_mode in ("riesz", "both"):
        out["riesz_kern_mean"] = riesz_kern_mean
        out["riesz_kern_var"] = riesz_kern_var

    return out


def plot_nc_curves(rows: List[Dict[str, Any]], out_path: str, kernel_mode: str) -> None:
    if not HAS_MPL or not rows:
        return
    layers = [r["layer"] for r in rows]
    panels = [
        ("nc1_cdnv", "NC1 CDNV (-snr)"),
        ("norms_var", "Norms var (-nor)"),
        ("nc2_etf_error", "ETF error (-etf)"),
        ("log_kern_var", "Log kernel var (-kern log)"),
        ("nc3_dual_error", "Duality error (-dual)"),
        ("nc4_agree", "NC4 agreement (-decs)"),
        ("simcos_mean", "simcos mean (NC3)"),
    ]
    if kernel_mode in ("riesz", "both"):
        panels.insert(4, ("riesz_kern_var", "Riesz kernel var"))

    n = len(panels)
    ncols = 3
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 3.2 * nrows), sharex=True)
    axes_flat = np.array(axes).reshape(-1)
    for i, (key, title) in enumerate(panels):
        ax = axes_flat[i]
        vals = [r.get(key, float("nan")) for r in rows]
        ax.plot(layers, vals, marker="o", ms=3, lw=1.5)
        ax.set_title(title, fontsize=10)
        ax.grid(True, alpha=0.3)
        if i >= (nrows - 1) * ncols:
            ax.set_xlabel("layer")
    for j in range(len(panels), len(axes_flat)):
        axes_flat[j].axis("off")
    fig.suptitle("Neural collapse suite vs layer (answer_token, s⁻)")
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            f"Requested {args.device} but CUDA is unavailable."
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
    lm_head_w = find_lm_head(model).weight.detach().cpu().to(torch.float32)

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

    W = lm_head_w[token_ids_kept]

    if args.save_hidden:
        np.savez_compressed(
            os.path.join(args.out_dir, "hidden_states.npz"),
            H=H_stack,
            Y=Y,
            token_ids=token_ids_kept,
            ids=np.array(valid_ids)[row_mask],
        )

    fieldnames = ["layer"] + METRIC_FIELDS
    if args.kernel in ("riesz", "both"):
        fieldnames = fieldnames + ["riesz_kern_mean", "riesz_kern_var"]

    per_layer: List[Dict[str, Any]] = []
    Y_t = torch.from_numpy(Y)
    for ell in tqdm(range(H_stack.shape[1]), desc="NC metrics"):
        metrics = compute_layer_nc_metrics(
            torch.from_numpy(H_stack[:, ell, :]),
            Y_t,
            W,
            args.tile_size,
            args.kernel,
        )
        metrics["layer"] = ell
        per_layer.append(metrics)

    csv_path = os.path.join(args.out_dir, "nc_per_layer.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in per_layer:
            writer.writerow({k: row.get(k, "") for k in fieldnames})

    scalar_keys = [k for k in fieldnames if k != "layer"]
    summary = {
        "model_name": args.model_name,
        "dataset": args.dataset,
        "class_mode": "answer_token",
        "kernel": args.kernel,
        "metrics": {
            "NC1": "nc1_cdnv (-snr)",
            "GNC2_norms": "norms_mean/var, norms_log_mean/var (-nor)",
            "NC2_etf": "nc2_etf_error, interfere_mean/var (-etf)",
            "GNC2_kernel": "log_kern_mean/var (-kern log)",
            "NC3": "nc3_dual_error, simdot/simcos/dists (-dual)",
            "NC4": "nc4_agree, nc4_hits, nc4_misses (-decs)",
        },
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
        "final": {k: per_layer[-1].get(k) for k in scalar_keys},
        "peak_nc1_layer": int(max(per_layer, key=lambda r: r["nc1_cdnv"])["layer"]),
    }
    json_path = os.path.join(args.out_dir, "nc_summary.json")
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)

    fig_path = os.path.join(args.out_dir, "fig_nc_layers.png")
    plot_nc_curves(per_layer, fig_path, args.kernel)

    print(f"\nDone. Wrote:\n  {csv_path}\n  {json_path}\n  {fig_path}")


if __name__ == "__main__":
    main()

