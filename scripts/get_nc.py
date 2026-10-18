#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_SRC = os.path.join(_ROOT, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

# Collection-only imports are local below, so cached NC analysis does not need
# dataset loaders or the full experiment stack. Metric definitions are unchanged.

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

# CSV column order
METRIC_FIELDS = [
    "nc1_cdnv",
    "vci",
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
    p.add_argument(
        "--class_mode", default="answer_token",
        choices=["answer_token", "behavioral"],
        help="answer_token: Y=b_div token id (NC1–NC4). "
             "behavioral: Y=collapse/flip[/other] (NC1–NC2 only, see "
             "--collapse_rule); metrics on s⁻, s⁺, and s₀ hidden states.",
    )
    p.add_argument(
        "--collapse_rule", default="soft", choices=["soft", "token"],
        help="behavioral mode only, how collapse (C) is decided. Flip (F_N) "
             "is always classify_pair's soft-match rule, and O (other, "
             "neither flip nor collapse) is always kept as a third class so "
             "NC metrics are computed over all three cases together. "
             "'soft' (default): collapse is also classify_pair's soft-match "
             "rule on the full response -- same mechanism as flip. "
             "'token': collapse = the model's first predicted token under s⁻ "
             "equals a_div (the correct answer's first divergent token), a "
             "literal token-id match instead of soft-match.",
    )
    p.add_argument("--gen_max_tokens", type=int, default=32,
                   help="Greedy decode length for behavioral labeling when "
                        "responses are not in --tri_jsonl")
    p.add_argument("--tri_jsonl", default="",
                   help="Recommended for behavioral mode (cached s+/s-/s0 responses)")
    p.add_argument("--out_dir", default="./nc_out/llama_hotpot")
    p.add_argument(
        "--label_shuffle", action="store_true",
        help="Permute class labels before NC metrics (null control; uses --seed). "
             "Also writes nc_per_layer.csv (true labels) for same-run comparison.",
    )
    p.add_argument("--save_hidden", action="store_true")
    return p.parse_args()


def _trip_record(
    trip_id: str,
    trip: Dict[str, Any],
    responses: Optional[Dict[str, str]] = None,
) -> Optional[Dict[str, Any]]:
    sm = trip.get("s_minus") or {}
    sp = trip.get("s_plus") or {}
    sn = trip.get("s_null") or {}
    if not sm.get("prompt"):
        return None
    rec: Dict[str, Any] = {
        "id": str(trip_id),
        "prompt": sm["prompt"],
        "prompt_plus": sp.get("prompt", ""),
        "prompt_null": sn.get("prompt", ""),
        "gold_a": trip.get("gold_a", ""),
        "gold_b": trip.get("gold_b", ""),
    }
    if responses:
        rec["p_response"] = responses.get("p_response", "")
        rec["m_response"] = responses.get("m_response", "")
        rec["s0_response"] = responses.get("s0_response", "")
    return rec


def load_triplets(args: argparse.Namespace) -> List[Dict[str, Any]]:
    from multihop_data_loader import load_samples
    from tri_support_construction import build_tri_support_triplets
    from evidence_knowledge_competition import rebuild_triplet_with_explicit_gold_b, load_responses_from_jsonl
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
            out.append(_trip_record(str(sid), trip, resp))
        print(f"  rebuilt {len(out)} triplets from jsonl")
        return [r for r in out if r is not None]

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
        out.append(_trip_record(str(t.get("id", len(out))), t))
    print(f"  built {len(out)} triplets")
    return [r for r in out if r is not None]


def filter_by_min_per_class(
    Y_contig: np.ndarray,
    token_ids: Optional[np.ndarray],
    min_per_class: int,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], List[int], List[int]]:
    counts = Counter(int(y) for y in Y_contig)
    keep_old = sorted(c for c, n in counts.items() if n >= min_per_class)
    if not keep_old:
        raise RuntimeError(
            f"No classes with >={min_per_class} samples "
            f"(max count={max(counts.values()) if counts else 0})"
        )
    old_to_new = {c: i for i, c in enumerate(keep_old)}
    new_token_ids = None
    if token_ids is not None:
        new_token_ids = np.array([int(token_ids[c]) for c in keep_old], dtype=np.int64)
    row_mask = np.array([int(y) in old_to_new for y in Y_contig], dtype=bool)
    Y_f = np.array([old_to_new[int(y)] for y in Y_contig[row_mask]], dtype=np.int64)
    class_counts = [counts[c] for c in keep_old]
    return row_mask, Y_f, new_token_ids, class_counts, keep_old


BEHAVIORAL_LABELS = {"O": 0, "F_N": 1, "C": 2}  # 3-class; O kept for both rules

# Tri-support prompt variants for behavioral-mode NC (hidden states at readout).
SUPPORT_VARIANTS: List[Tuple[str, str]] = [
    ("s_minus", "prompt"),
    ("s_plus", "prompt_plus"),
    ("s_null", "prompt_null"),
]
SUPPORT_DISPLAY = {"s_minus": "s⁻", "s_plus": "s⁺", "s_null": "s₀"}
SUPPORT_COLORS = {"s_minus": "C0", "s_plus": "C1", "s_null": "C2"}


def behavioral_label(
    trip: Dict[str, Any],
    model,
    tokenizer,
    device: str,
    gen_max_tokens: int,
    collapse_rule: str = "soft",
) -> Optional[int]:
    """Return the group's integer label (see BEHAVIORAL_LABELS); None if
    missing prompts. Flip (F_N) is always classify_pair's soft-match rule.

    collapse_rule='soft' (default): collapse (C) is also soft-match
    (classify_pair, unmodified) -- both cases decided the same way.
    collapse_rule='token': collapse (C) is a literal token-id match against
    a_div instead (classify_pair_token_collapse).
    O (other, neither) is kept as its own class either way.
    """
    from evidence_knowledge_competition import classify_pair, classify_pair_token_collapse, greedy_response
    from ekc_circuit_utils import candidate_first_div_token_ids
    if all(k in trip for k in ("p_response", "m_response", "s0_response")):
        p_resp = trip["p_response"]
        m_resp = trip["m_response"]
        s0_resp = trip["s0_response"]
    else:
        pp = trip.get("prompt_plus", "")
        pm = trip.get("prompt", "")
        pn = trip.get("prompt_null", "")
        if not (pp and pm and pn):
            return None
        p_resp = greedy_response(model, tokenizer, pp, device, gen_max_tokens)
        m_resp = greedy_response(model, tokenizer, pm, device, gen_max_tokens)
        s0_resp = greedy_response(model, tokenizer, pn, device, gen_max_tokens)

    if collapse_rule == "token":
        try:
            a_div, _, _ = candidate_first_div_token_ids(
                tokenizer, trip["gold_a"], trip["gold_b"],
            )
        except Exception:
            a_div = -1
        group = classify_pair_token_collapse(
            p_resp, m_resp, s0_resp, trip["gold_a"], trip["gold_b"],
            a_div, tokenizer,
        )
        return BEHAVIORAL_LABELS.get(group)

    group = classify_pair(
        p_resp, m_resp, s0_resp, trip["gold_a"], trip["gold_b"],
    )
    return BEHAVIORAL_LABELS.get(group)


def _tensor_mean_var(x: torch.Tensor) -> Tuple[float, float]:
    return float(x.mean().item()), float(x.var().item())


def _triu_mean_var(grid: torch.Tensor) -> Tuple[float, float]:
    """Upper-triangle mean/var (matches lib/statistics.triu_stats)"""
    mean = symm_reduce(grid)
    var = symm_reduce(grid, lambda row: ((row - mean) ** 2).sum())
    return float(mean.item()), float(var.item())


def _vector_metric_stats(vec: torch.Tensor) -> Tuple[float, float]:
    return _tensor_mean_var(vec)


def compute_vci(H: np.ndarray, Y: np.ndarray, sv_eps: float = 1e-10) -> float:
    """Variability Collapse Index (Xu & Liu, ICML 2023).

    VCI = 1 - Tr[Σ_T^† Σ_B] / rank(Σ_B), with covariances as in Eq. 1–3:
      Σ_W = (1/N) Σ_k Σ_{i∈k} (h_{k,i}-μ_k)(h_{k,i}-μ_k)^T
      Σ_B = (1/K) Σ_k (μ_k-μ_G)(μ_k-μ_G)^T
      Σ_T = (1/N) Σ_{k,i} (h_{k,i}-μ_G)(h_{k,i}-μ_G)^T

    Uses rank(Σ_B) = min(d, K-1) per the paper. O(N^2 d) via thin SVD (N ≪ d).
    """
    H = np.asarray(H, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.int64).reshape(-1)
    N, d = H.shape
    K = int(Y.max()) + 1 if Y.size else 0
    if K < 2 or N < 2:
        return float("nan")

    rank_b = min(d, K - 1)
    if rank_b <= 0:
        return float("nan")

    mu_g = H.mean(axis=0)
    class_means = np.empty((K, d), dtype=np.float64)
    for k in range(K):
        mask = Y == k
        if not np.any(mask):
            return float("nan")
        class_means[k] = H[mask].mean(axis=0)

    # Tr[Σ_T^† Σ_B] with Σ_T = H_c^T H_c / N, Σ_B = M_c^T M_c / K
    H_c = H - mu_g
    _, s, vt = np.linalg.svd(H_c, full_matrices=False)
    s2 = s * s
    if s2.size == 0:
        return float("nan")
    thresh = sv_eps * float(s2.max())
    inv_s2 = np.where(s2 > thresh, 1.0 / s2, 0.0)

    M_c = class_means - mu_g
    mv = M_c @ vt.T
    trace = (N / K) * float(np.sum(inv_s2 * np.sum(mv * mv, axis=0)))
    return float(1.0 - trace / rank_b)


def _run_nc_per_layer(
    H_stack: np.ndarray,
    Y: np.ndarray,
    W: Optional[torch.Tensor],
    tile_size: int,
    kernel_mode: str,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    Y_t = torch.from_numpy(Y)
    for ell in tqdm(range(H_stack.shape[1]), desc="NC metrics"):
        metrics = compute_layer_nc_metrics(
            torch.from_numpy(H_stack[:, ell, :]),
            Y_t,
            W,
            tile_size,
            kernel_mode,
        )
        metrics["layer"] = ell
        rows.append(metrics)
    return rows


def _class_mean_separation(H_l: np.ndarray, Y: np.ndarray) -> float:
    """L2 distance between class means (K=2 diagnostic; NaN if K!=2)."""
    K = int(Y.max()) + 1 if Y.size else 0
    if K != 2:
        return float("nan")
    m0 = H_l[Y == 0].mean(axis=0)
    m1 = H_l[Y == 1].mean(axis=0)
    return float(np.linalg.norm(m1 - m0))


def _shuffle_metric_comparison(
    real: List[Dict[str, Any]],
    shuffled: List[Dict[str, Any]],
    key: str,
) -> Dict[str, float]:
    r = np.array([row[key] for row in real], dtype=np.float64)
    s = np.array([row[key] for row in shuffled], dtype=np.float64)
    delta = np.abs(r - s)
    corr = float(np.corrcoef(r, s)[0, 1]) if len(r) > 1 else float("nan")
    return {
        "mean_abs_delta": float(delta.mean()),
        "max_abs_delta": float(delta.max()),
        "final_real": float(r[-1]),
        "final_shuffled": float(s[-1]),
        "curve_correlation": corr,
    }


def _shuffle_nc1_comparison(
    real: List[Dict[str, Any]],
    shuffled: List[Dict[str, Any]],
) -> Dict[str, float]:
    out = _shuffle_metric_comparison(real, shuffled, "nc1_cdnv")
    return {
        "mean_abs_nc1_delta": out["mean_abs_delta"],
        "max_abs_nc1_delta": out["max_abs_delta"],
        "final_nc1_real": out["final_real"],
        "final_nc1_shuffled": out["final_shuffled"],
        "nc1_curve_correlation": out["curve_correlation"],
    }


@torch.no_grad()
def compute_layer_nc_metrics(
    H_l: torch.Tensor,
    Y: torch.Tensor,
    W: Optional[torch.Tensor],
    tile_size: int,
    kernel_mode: str,
) -> Dict[str, float]:
    """Full linguistic-collapse metric suite for one layer"""
    K = int(Y.max().item()) + 1 if Y.numel() else 0
    d = H_l.shape[1]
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
    vci = compute_vci(H_l.cpu().numpy(), Y.cpu().numpy())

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

    nan = float("nan")
    if W is None:
        dual = simdot_mean = simdot_var = simcos_mean = simcos_var = nan
        dists_mean = dists_var = nc4_agree = nc4_hits = nc4_misses = nan
    else:
        W32 = W.to(torch.float32)
        dual = float(self_duality_error(W32, M, mG))
        simdot_mean, simdot_var = _vector_metric_stats(similarities(W32, M, mG))
        simcos_mean, simcos_var = _vector_metric_stats(similarities(W32, M, mG, cos=True))
        dists_mean, dists_var = _vector_metric_stats(distance_norms(W32, M, mG))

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
        "vci": vci,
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


def plot_nc_curves(
    rows_by_variant: Dict[str, List[Dict[str, Any]]],
    out_path: str,
    kernel_mode: str,
    class_mode: str,
) -> None:
    if not HAS_MPL or not rows_by_variant:
        return
    first_rows = next(iter(rows_by_variant.values()))
    if not first_rows:
        return
    layers = [r["layer"] for r in first_rows]
    L = max(layers) if layers else 1
    if L == 0:
        L = 1
    depth = [ell / L for ell in layers]
    # Last half of layers (inclusive), used by the NC1 log inset panel.
    half_start = (max(layers) + 1) // 2
    panels = [
        ("nc1_cdnv", "NC1 CDNV (-snr)"),
        ("nc1_cdnv_log_half", f"NC1 CDNV layers ≥{half_start} (log)"),
        ("vci", "VCI (Xu & Liu)"),
        ("norms_var", "Norms var (-nor)"),
        ("nc2_etf_error", "ETF error (-etf)"),
        ("log_kern_var", "Log kernel var (-kern log)"),
        ("nc3_dual_error", "Duality error (-dual)"),
        ("nc4_agree", "NC4 agreement (-decs)"),
        ("simcos_mean", "simcos mean (NC3)"),
    ]
    if kernel_mode in ("riesz", "both"):
        panels.insert(5, ("riesz_kern_var", "Riesz kernel var"))

    n = len(panels)
    ncols = 3
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 3.2 * nrows), sharex=True)
    axes_flat = np.array(axes).reshape(-1)
    variant_order = [v for v, _ in SUPPORT_VARIANTS if v in rows_by_variant]
    if not variant_order:
        variant_order = list(rows_by_variant.keys())
    for i, (key, title) in enumerate(panels):
        ax = axes_flat[i]
        log_half = key == "nc1_cdnv_log_half"
        metric_key = "nc1_cdnv" if log_half else key
        for variant in variant_order:
            rows = rows_by_variant[variant]
            xs: List[float] = []
            ys: List[float] = []
            for ell, d, row in zip(layers, depth, rows):
                if log_half and int(ell) < half_start:
                    continue
                v = float(row.get(metric_key, float("nan")))
                if log_half and (not math.isfinite(v) or v <= 0):
                    continue
                xs.append(d)
                ys.append(v)
            ax.plot(
                xs, ys,
                marker="o", ms=3, lw=1.5,
                color=SUPPORT_COLORS.get(variant),
                label=SUPPORT_DISPLAY.get(variant, variant),
            )
        if log_half:
            ax.set_yscale("log")
        ax.set_title(title, fontsize=10)
        ax.grid(True, alpha=0.3, which="both" if log_half else "major")
        if len(variant_order) > 1:
            ax.legend(fontsize=7, loc="best")
        if i >= (nrows - 1) * ncols:
            ax.set_xlabel("layer / L")
    for j in range(len(panels), len(axes_flat)):
        axes_flat[j].axis("off")
    if len(variant_order) > 1:
        support_note = ", ".join(
            SUPPORT_DISPLAY.get(v, v) for v in variant_order
        )
    else:
        support_note = SUPPORT_DISPLAY.get(variant_order[0], variant_order[0])
    fig.suptitle(f"Neural collapse suite vs layer ({class_mode}, {support_note})")
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    from layer_tri_support import _auto_max_length
    from ekc_circuit_utils import candidate_first_div_token_ids, find_decoder_layers, find_lm_head
    from ekc_tuned_lens import capture_readout_hidden_states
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

    H_lists: Dict[str, List[np.ndarray]] = {}
    label_raw: List[int] = []
    valid_ids: List[str] = []

    if args.class_mode == "behavioral":
        variants = SUPPORT_VARIANTS
        H_lists = {v: [] for v, _ in variants}
        desc = "label+forward (s⁻/s⁺/s₀)"
    else:
        variants = [("s_minus", "prompt")]
        H_lists = {"s_minus": []}
        desc = "forward s_minus"

    for trip in tqdm(triplets, desc=desc):
        if args.class_mode == "behavioral":
            y = behavioral_label(
                trip, model, tokenizer, args.device, args.gen_max_tokens,
                collapse_rule=args.collapse_rule,
            )
            if y is None:
                continue
        else:
            try:
                _, b_div, _ = candidate_first_div_token_ids(
                    tokenizer, trip["gold_a"], trip["gold_b"],
                )
            except Exception:
                b_div = -1
            if b_div < 0:
                continue
            y = int(b_div)

        captured: Dict[str, np.ndarray] = {}
        ok = True
        for variant, prompt_key in variants:
            prompt = trip.get(prompt_key, "")
            if not prompt:
                ok = False
                break
            H = capture_readout_hidden_states(
                model, tokenizer, prompt, max_length, args.device,
            )
            if H is None or H.shape[0] != n_layers + 1:
                ok = False
                break
            captured[variant] = H
        if not ok:
            continue

        for variant, _ in variants:
            H_lists[variant].append(captured[variant])
        label_raw.append(y)
        valid_ids.append(trip["id"])

    if not label_raw:
        raise RuntimeError("Too few valid forwards: 0")

    n_valid = len(label_raw)
    if n_valid < 10:
        raise RuntimeError(f"Too few valid forwards: {n_valid}")

    H_stacks: Dict[str, np.ndarray] = {
        v: np.stack(H_lists[v], axis=0).astype(np.float32) for v in H_lists
    }
    label_arr = np.array(label_raw, dtype=np.int64)
    ref_stack = next(iter(H_stacks.values()))
    print(
        f"Captured N={ref_stack.shape[0]}, layers={ref_stack.shape[1]}, "
        f"d={ref_stack.shape[2]}"
    )
    if len(H_stacks) > 1:
        print(f"  support variants: {', '.join(H_stacks)}")

    token_ids_kept: Optional[np.ndarray] = None
    behavioral_label_names = {v: k for k, v in BEHAVIORAL_LABELS.items()}
    if args.class_mode == "behavioral":
        Y_sparse = label_arr
        counts_str = ", ".join(
            f"{behavioral_label_names[v]}={int((Y_sparse == v).sum())}"
            for v in sorted(behavioral_label_names)
        )
        print(f"Behavioral groups before filter ({args.collapse_rule}): {counts_str}")
    else:
        uniq_toks = sorted(set(label_arr.tolist()))
        tok_to_cls = {t: i for i, t in enumerate(uniq_toks)}
        Y_sparse = np.array([tok_to_cls[t] for t in label_arr], dtype=np.int64)
        token_ids_kept = np.array(uniq_toks, dtype=np.int64)

    row_mask, Y, token_ids_kept, class_counts, keep_old = filter_by_min_per_class(
        Y_sparse, token_ids_kept, args.min_per_class,
    )
    H_stacks = {v: H_stacks[v][row_mask] for v in H_stacks}
    H_stack = H_stacks["s_minus"]
    print(
        f"After min_per_class>={args.min_per_class}: "
        f"N={H_stack.shape[0]}, K={len(class_counts)} classes"
    )

    if args.label_shuffle:
        rng = np.random.default_rng(args.seed)
        Y_eval = rng.permutation(Y)
        print(f"Label shuffle: permuted Y (seed={args.seed}) for NC null control")
    else:
        Y_eval = Y

    W: Optional[torch.Tensor] = None
    if args.class_mode == "answer_token":
        assert token_ids_kept is not None
        W = lm_head_w[token_ids_kept]
    else:
        print("Behavioral mode: NC3/NC4 omitted (no token-aligned classifier rows).")

    if args.save_hidden:
        hidden_payload: Dict[str, Any] = {
            "Y": Y,
            "ids": np.array(valid_ids)[row_mask],
            "class_mode": np.array(args.class_mode),
        }
        for variant, stack in H_stacks.items():
            hidden_payload[f"H_{variant}"] = stack
        if token_ids_kept is not None:
            hidden_payload["token_ids"] = token_ids_kept
        np.savez_compressed(
            os.path.join(args.out_dir, "hidden_states.npz"),
            **hidden_payload,
        )

    fieldnames = ["layer"] + METRIC_FIELDS
    if args.kernel in ("riesz", "both"):
        fieldnames = fieldnames + ["riesz_kern_mean", "riesz_kern_var"]

    per_layer_by_variant: Dict[str, List[Dict[str, Any]]] = {}
    per_layer_real_by_variant: Dict[str, List[Dict[str, Any]]] = {}
    for variant, stack in H_stacks.items():
        per_layer_real = _run_nc_per_layer(
            stack, Y, W, args.tile_size, args.kernel,
        )
        per_layer_real_by_variant[variant] = per_layer_real
        if args.label_shuffle:
            per_layer_by_variant[variant] = _run_nc_per_layer(
                stack, Y_eval, W, args.tile_size, args.kernel,
            )
        else:
            per_layer_by_variant[variant] = per_layer_real

    per_layer = per_layer_by_variant["s_minus"]
    per_layer_real = per_layer_real_by_variant["s_minus"]

    out_suffix = "_shuffled" if args.label_shuffle else ""
    csv_paths: List[str] = []
    for variant, rows in per_layer_by_variant.items():
        suffix = out_suffix
        if len(per_layer_by_variant) > 1:
            suffix = f"_{variant}{suffix}"
        csv_path = os.path.join(args.out_dir, f"nc_per_layer{suffix}.csv")
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                writer.writerow({k: row.get(k, "") for k in fieldnames})
        csv_paths.append(csv_path)
    csv_path = csv_paths[0]

    if args.label_shuffle:
        for variant, rows in per_layer_real_by_variant.items():
            suffix = f"_{variant}" if len(per_layer_real_by_variant) > 1 else ""
            real_csv = os.path.join(args.out_dir, f"nc_per_layer{suffix}.csv")
            with open(real_csv, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
                writer.writeheader()
                for row in rows:
                    writer.writerow({k: row.get(k, "") for k in fieldnames})

    scalar_keys = [k for k in fieldnames if k != "layer"]
    summary = {
        "model_name": args.model_name,
        "dataset": args.dataset,
        "class_mode": args.class_mode,
        "label_shuffle": args.label_shuffle,
        "kernel": args.kernel,
        "metrics": {
            "NC1": "nc1_cdnv (-snr)",
            "VCI": "vci (Xu & Liu ICML 2023; lower = more collapsed)",
            "GNC2_norms": "norms_mean/var, norms_log_mean/var (-nor)",
            "NC2_etf": "nc2_etf_error, interfere_mean/var (-etf)",
            "GNC2_kernel": "log_kern_mean/var (-kern log)",
        },
        "n_pairs_requested": args.n_pairs,
        "n_examples_used": int(H_stack.shape[0]),
        "n_classes": int(len(class_counts)),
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
    if len(per_layer_by_variant) > 1:
        summary["support_variants"] = list(per_layer_by_variant.keys())
        summary["by_support"] = {}
        for variant, rows in per_layer_by_variant.items():
            summary["by_support"][variant] = {
                "display": SUPPORT_DISPLAY.get(variant, variant),
                "final": {k: rows[-1].get(k) for k in scalar_keys},
                "peak_nc1_layer": int(
                    max(rows, key=lambda r: r["nc1_cdnv"])["layer"]
                ),
            }
    if args.class_mode == "answer_token":
        summary["metrics"]["NC3"] = "nc3_dual_error, simdot/simcos/dists (-dual)"
        summary["metrics"]["NC4"] = "nc4_agree, nc4_hits, nc4_misses (-decs)"
    else:
        summary["collapse_rule"] = args.collapse_rule
        summary["behavioral_labels"] = {
            str(v): behavioral_label_names[v] for v in sorted(behavioral_label_names)
        }
        summary["nc3_nc4"] = "omitted (behavioral labels lack lm_head rows)"
        for cls_id, cnt in zip(keep_old, class_counts):
            summary["class_counts"][behavioral_label_names.get(cls_id, str(cls_id))] = int(cnt)
    if args.label_shuffle:
        summary["shuffle_seed"] = args.seed
        final_ell = H_stack.shape[1] - 1
        summary["shuffle_comparison"] = _shuffle_nc1_comparison(
            per_layer_real, per_layer,
        )
        summary["shuffle_comparison"]["vci"] = _shuffle_metric_comparison(
            per_layer_real, per_layer, "vci",
        )
        summary["shuffle_comparison"]["final_class_mean_sep_real"] = _class_mean_separation(
            H_stack[:, final_ell, :], Y,
        )
        summary["shuffle_comparison"]["final_class_mean_sep_shuffled"] = (
            _class_mean_separation(H_stack[:, final_ell, :], Y_eval)
        )
        print(
            "Shuffle vs true NC1: "
            f"mean|Δ|={summary['shuffle_comparison']['mean_abs_nc1_delta']:.4g}, "
            f"max|Δ|={summary['shuffle_comparison']['max_abs_nc1_delta']:.4g}, "
            f"curve r={summary['shuffle_comparison']['nc1_curve_correlation']:.4f}; "
            f"VCI mean|Δ|={summary['shuffle_comparison']['vci']['mean_abs_delta']:.4g}"
        )
    json_path = os.path.join(args.out_dir, f"nc_summary{out_suffix}.json")
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)

    fig_path = os.path.join(args.out_dir, f"fig_nc_layers{out_suffix}.png")
    plot_title = args.class_mode + (" (label shuffle)" if args.label_shuffle else "")
    plot_nc_curves(per_layer_by_variant, fig_path, args.kernel, plot_title)

    print(f"\nDone. Wrote:")
    for p in csv_paths:
        print(f"  {p}")
    print(f"  {json_path}")
    print(f"  {fig_path}")


if __name__ == "__main__":
    main()
