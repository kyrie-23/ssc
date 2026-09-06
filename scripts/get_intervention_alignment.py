#!/usr/bin/env python3
"""
get_intervention_alignment.py -- score the −D prior-suppression intervention
against get_ab_alignment.py's FIXED empirical prototypes.

For each C_recollapse pair (mid-layers briefly favored evidence b, final
layer reasserted a -- see ekc_trajectory_analysis.py), applies
ekc_trajectory_intervention.py's Intervention A ("suppress_negative": strip
only the negative-along-d, i.e. prior-restoring, component of each late
layer's residual update) to the s⁻ prompt, captures the full-depth readout
hidden state under the intervention, and scores it -- layer by layer --
against the SAME a/b class-mean prototypes get_ab_alignment.py already built
from the full usable pool (persisted via --save_prototypes as
ab_prototypes.npz). Unintervened s⁻/s⁺/s⁰ baselines are captured fresh in
THIS run, through the same code path as the intervened condition -- not
read from get_ab_alignment.py's (separately captured) per-example npz,
since comparing across two different capture sessions risks a silent
pipeline/version mismatch swamping the actual intervention effect.

Question this answers: does suppressing only the prior-restoring residual
update in the late layers make the intervened s⁻ align_a/align_b curve
flatten back toward the s⁺/s⁰ level? If so, the late-layer NC/alignment
divergence is the aggregate footprint of that specific restoring
computation, not just a correlate of the eventual behavioral outcome.

Prerequisites (must already exist on disk):
    outputs/ekc_matrix/<cell>/ekc_per_pair.npz        (evidence_knowledge_competition.py)
    outputs/ekc_trajectory/<cell>/ekc_trajectory_per_pair.npz (ekc_trajectory_analysis.py)
    <alignment_run_dir>/ab_prototypes.npz             (get_ab_alignment.py)
    <alignment_run_dir>/ab_alignment_per_example_C.npz (get_ab_alignment.py, --tri_jsonl run)

Usage::

    python scripts/get_intervention_alignment.py \\
        --alignment_run_dir nc_out/qwen_hotpot_2k \\
        --dataset hotpot --model_short qwen \\
        --tri_jsonl nc_out/qwen_hotpot_2k/tri_responses.jsonl \\
        --load_n_pairs 6000 \\
        --out_dir nc_out/qwen_hotpot_2k/intervention_alignment
"""
from __future__ import annotations

import argparse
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
from ekc_circuit_utils import find_decoder_layers, find_lm_head, tokenize_with_truncation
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
        description="Score the -D prior-suppression intervention against fixed a/b prototypes")
    p.add_argument("--alignment_run_dir", required=True,
                   help="get_ab_alignment.py run dir (has ab_prototypes.npz and "
                        "ab_alignment_per_example_C.npz)")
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
    p.add_argument("--tri_jsonl", required=True,
                   help="Cached tri_responses.jsonl (gen_responses.py) -- reused "
                        "directly, does not need to live under outputs/tri_support_matrix/")
    p.add_argument("--load_n_pairs", type=int, default=6000,
                   help="Must be >= the sample_size used by the get_nc.py run that "
                        "produced --tri_jsonl, or the raw-sample lookup misses ids "
                        "(hotpot's loader is a fixed shuffle truncated to this size).")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--window_mode", default="late_recollapse_band",
                   choices=["late_recollapse_band", "tau_down", "tau_down_to_end", "late_band"])
    p.add_argument("--late_recollapse_min_frac", type=float, default=0.75)
    p.add_argument("--lam", type=float, default=1.0)
    p.add_argument("--n_pairs_max", type=int, default=80,
                   help="Cap on |C_recollapse| pairs (controls runtime).")
    p.add_argument("--max_length", type=int, default=0)
    p.add_argument("--out_dir", default="")
    return p.parse_args()


def cell_name(short: str, dataset: str) -> str:
    return f"{short}_{dataset}"


@torch.no_grad()
def capture_readout_states(model, tokenizer, prompt: str, max_length: int, device: str,
                            hook_ctx) -> Optional[np.ndarray]:
    """One forward with (or without) an active intervention hook; returns
    (L+1, d) hidden states at the readout position -- same convention as
    ekc_tuned_lens.capture_readout_hidden_states / get_ab_alignment's H."""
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


class _NullCtx:
    def __enter__(self): return self
    def __exit__(self, *exc): return False


def score_against_prototypes(
    H: np.ndarray, a_div: int, b_tokens: List[int],
    a_class_ids: np.ndarray, a_class_means: np.ndarray,
    b_class_ids: np.ndarray, b_class_means: np.ndarray,
    mu_g: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Per-layer (align_a, align_b) of one captured (L,d) hidden-state stack
    against the FIXED prototypes -- no LOO (this example was never in the
    pool that built them). b uses the same multi-token average as
    get_ab_alignment.b_full_prototypes: one lookup per token in the gold_b
    tokenization, averaged."""
    L = H.shape[0]
    align_a = np.full(L, np.nan, dtype=np.float64)
    align_b = np.full(L, np.nan, dtype=np.float64)
    a_idx_map = {int(c): i for i, c in enumerate(a_class_ids)}
    b_idx_map = {int(c): i for i, c in enumerate(b_class_ids)}
    a_pos = a_idx_map.get(int(a_div))
    b_positions = [b_idx_map[t] for t in b_tokens if t in b_idx_map]

    for ell in range(L):
        h_c = H[ell].astype(np.float64) - mu_g[ell].astype(np.float64)
        nh = np.linalg.norm(h_c)
        if nh <= 0:
            continue
        if a_pos is not None:
            va = a_class_means[ell, a_pos].astype(np.float64) - mu_g[ell].astype(np.float64)
            nv = np.linalg.norm(va)
            if nv > 0:
                align_a[ell] = float(np.dot(h_c, va) / (nh * nv))
        if b_positions:
            vecs = [b_class_means[ell, p].astype(np.float64) for p in b_positions]
            vb = np.mean(vecs, axis=0) - mu_g[ell].astype(np.float64)
            nv = np.linalg.norm(vb)
            if nv > 0:
                align_b[ell] = float(np.dot(h_c, vb) / (nh * nv))
    return align_a, align_b


def nc3_cosine_to_unembedding(
    H: np.ndarray, a_div: int, b_div: int, mu_g: np.ndarray, W_U: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Per-layer NC3 (RESEARCH_LOG.md's directional-readout metric): cosine
    of the centered hidden state to the STATIC unembedding row of a token
    (W_U[token_id]), not to an empirical class mean. Per-example, no class
    pooling needed -- unlike score_against_prototypes this scales fine to a
    handful of examples. -D suppression edits exactly along
    d=(W_U[b_div]-W_U[a_div])/||.||, so this is the metric most directly on
    the intervention's own axis."""
    L = H.shape[0]
    nc3_a = np.full(L, np.nan, dtype=np.float64)
    nc3_b = np.full(L, np.nan, dtype=np.float64)
    wa = W_U[a_div].astype(np.float64)
    wb = W_U[b_div].astype(np.float64)
    for ell in range(L):
        h_c = H[ell].astype(np.float64) - mu_g[ell].astype(np.float64)
        nh = np.linalg.norm(h_c)
        if nh <= 0:
            continue
        na = np.linalg.norm(wa)
        if na > 0:
            nc3_a[ell] = float(np.dot(h_c, wa) / (nh * na))
        nb = np.linalg.norm(wb)
        if nb > 0:
            nc3_b[ell] = float(np.dot(h_c, wb) / (nh * nb))
    return nc3_a, nc3_b


def main() -> None:
    args = parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    cell = cell_name(args.model_short, args.dataset)
    out_dir = args.out_dir or os.path.join(args.alignment_run_dir, "intervention_alignment")
    os.makedirs(out_dir, exist_ok=True)
    if args.max_length <= 0:
        args.max_length = _auto_max_length(args.dataset, args.model_name)

    # ── fixed prototypes from get_ab_alignment.py ────────────────────────────
    proto_path = os.path.join(args.alignment_run_dir, "ab_prototypes.npz")
    if not os.path.isfile(proto_path):
        raise SystemExit(f"Missing {proto_path} -- run get_ab_alignment.py first.")
    proto = np.load(proto_path)
    a_class_ids = proto["a_class_ids"]
    b_class_ids = proto["b_class_ids"]
    a_class_means = proto["a_class_means_s_minus"]
    b_class_means = proto["b_class_means_s_minus"]
    mu_g = proto["mu_g_s_minus"]
    print(f"Loaded prototypes: {proto_path}  "
          f"(K_a={len(a_class_ids)}, K_b={len(b_class_ids)}, L={mu_g.shape[0]})")

    # ── unintervened baselines for the same ids (already scored, no recompute) ─
    base_c_path = os.path.join(args.alignment_run_dir, "ab_alignment_per_example_C.npz")
    if not os.path.isfile(base_c_path):
        raise SystemExit(
            f"Missing {base_c_path} -- run get_ab_alignment.py with --tri_jsonl "
            f"first (needed for the unintervened s-/s+/s0 baselines)."
        )
    base = np.load(base_c_path, allow_pickle=True)
    base_ids = np.asarray(base["ids"], dtype=object)
    base_idx = {str(x): i for i, x in enumerate(base_ids)}
    print(f"Loaded {len(base_ids)} unintervened Collapse-group baselines from {base_c_path}")

    # ── trajectory metadata: pick the C_recollapse subset ────────────────────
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
    print(f"C_recollapse (scheme={args.scheme}): {len(crec_ids)} candidates "
          f"out of {len(traj_ids)} scored pairs")
    if not crec_ids:
        raise SystemExit("No C_recollapse pairs found -- nothing to intervene on.")

    # ── gold_a/gold_b + raw samples to rebuild s- prompts ─────────────────────
    responses = load_responses_from_jsonl(args.tri_jsonl)
    print(f"Loading {args.load_n_pairs} raw samples ({args.dataset})...")
    base_raw = load_samples(args.dataset, args.load_n_pairs, args.seed,
                             short_answer_max_words=5)
    raw_by_id = {str(r["id"]): r for r in base_raw}

    targets: List[Tuple[str, Dict[str, Any], int]] = []
    n_no_resp = n_no_raw = n_rebuild_fail = 0
    for sid in crec_ids:
        resp = responses.get(sid)
        if resp is None:
            n_no_resp += 1; continue
        raw = raw_by_id.get(sid)
        if raw is None:
            n_no_raw += 1; continue
        gb = (resp.get("gold_b") or "").strip()
        if not gb:
            n_no_resp += 1; continue
        trip = rebuild_triplet_with_explicit_gold_b(raw, gb)
        if trip is None:
            n_rebuild_fail += 1; continue
        if sid not in base_idx:
            continue  # no unintervened baseline to compare against
        targets.append((sid, trip, tau_down_map[sid]))
    rng = random.Random(args.seed)
    rng.shuffle(targets)
    if args.n_pairs_max > 0 and len(targets) > args.n_pairs_max:
        targets = targets[: args.n_pairs_max]
    print(f"  usable C_recollapse pairs: {len(targets)}  "
          f"(no_resp={n_no_resp}, no_raw={n_no_raw}, rebuild_fail={n_rebuild_fail})")
    if not targets:
        raise SystemExit("No usable C_recollapse pairs after filtering.")

    # ── load model ────────────────────────────────────────────────────────────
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
    print(f"  n_layers = {n_layers}, prototype L = {mu_g.shape[0]}")
    W_U = find_lm_head(model).weight.detach().to(torch.float32).cpu().numpy()

    # ── run: matched pre/post capture + score, per pair ────────────────────────
    # Everything is captured fresh in THIS run, through the SAME code path,
    # for both the intervened and unintervened conditions -- comparing against
    # a saved baseline from a separate run/session risks a silent pipeline
    # mismatch (prompt reconstruction, library versions, etc.) swamping the
    # actual intervention effect with noise unrelated to it.
    ids_used: List[str] = []
    align_a_int, align_b_int = [], []
    align_a_pre, align_b_pre = [], []
    align_a_splus, align_b_splus = [], []
    align_a_snull, align_b_snull = [], []
    nc3_a_int, nc3_b_int = [], []
    nc3_a_pre, nc3_b_pre = [], []
    nc3_a_splus, nc3_b_splus = [], []
    nc3_a_snull, nc3_b_snull = [], []
    windows: List[List[int]] = []

    for sid, trip, tau_down in tqdm(targets, desc="intervention"):
        prompt = trip["s_minus"]["prompt"]
        d_info = get_d_direction(tokenizer, model, trip["gold_a"], trip["gold_b"])
        if d_info is None:
            continue
        d_dir, a_div, b_div_first = d_info
        b_ids = tokenizer.encode(" " + trip["gold_b"].strip(), add_special_tokens=False) \
            or tokenizer.encode(trip["gold_b"].strip(), add_special_tokens=False)
        b_ids = list(b_ids)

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
        H_pre  = capture_readout_states(model, tokenizer, prompt, args.max_length,
                                         args.device, _NullCtx())
        H_post = capture_readout_states(model, tokenizer, prompt, args.max_length,
                                         args.device, hook_ctx)
        H_splus = capture_readout_states(model, tokenizer, trip["s_plus"]["prompt"],
                                          args.max_length, args.device, _NullCtx())
        H_snull = capture_readout_states(model, tokenizer, trip["s_null"]["prompt"],
                                          args.max_length, args.device, _NullCtx())
        if H_pre is None or H_post is None or H_splus is None or H_snull is None:
            continue

        aa_pre,  bb_pre  = score_against_prototypes(
            H_pre, a_div, b_ids, a_class_ids, a_class_means, b_class_ids, b_class_means, mu_g)
        aa_i,    bb_i    = score_against_prototypes(
            H_post, a_div, b_ids, a_class_ids, a_class_means, b_class_ids, b_class_means, mu_g)
        aa_sp,   bb_sp   = score_against_prototypes(
            H_splus, a_div, b_ids, a_class_ids, a_class_means, b_class_ids, b_class_means, mu_g)
        aa_sn,   bb_sn   = score_against_prototypes(
            H_snull, a_div, b_ids, a_class_ids, a_class_means, b_class_ids, b_class_means, mu_g)

        n3a_pre,  n3b_pre  = nc3_cosine_to_unembedding(H_pre,   a_div, b_div_first, mu_g, W_U)
        n3a_i,    n3b_i    = nc3_cosine_to_unembedding(H_post,  a_div, b_div_first, mu_g, W_U)
        n3a_sp,   n3b_sp   = nc3_cosine_to_unembedding(H_splus, a_div, b_div_first, mu_g, W_U)
        n3a_sn,   n3b_sn   = nc3_cosine_to_unembedding(H_snull, a_div, b_div_first, mu_g, W_U)

        ids_used.append(sid)
        align_a_int.append(aa_i); align_b_int.append(bb_i)
        align_a_pre.append(aa_pre); align_b_pre.append(bb_pre)
        align_a_splus.append(aa_sp); align_b_splus.append(bb_sp)
        align_a_snull.append(aa_sn); align_b_snull.append(bb_sn)
        nc3_a_int.append(n3a_i); nc3_b_int.append(n3b_i)
        nc3_a_pre.append(n3a_pre); nc3_b_pre.append(n3b_pre)
        nc3_a_splus.append(n3a_sp); nc3_b_splus.append(n3b_sp)
        nc3_a_snull.append(n3a_sn); nc3_b_snull.append(n3b_sn)
        windows.append(W)

    if not ids_used:
        raise SystemExit("No pairs produced usable captures.")

    align_a_int = np.stack(align_a_int); align_b_int = np.stack(align_b_int)
    align_a_pre = np.stack(align_a_pre); align_b_pre = np.stack(align_b_pre)
    align_a_splus = np.stack(align_a_splus); align_b_splus = np.stack(align_b_splus)
    align_a_snull = np.stack(align_a_snull); align_b_snull = np.stack(align_b_snull)
    nc3_a_int = np.stack(nc3_a_int); nc3_b_int = np.stack(nc3_b_int)
    nc3_a_pre = np.stack(nc3_a_pre); nc3_b_pre = np.stack(nc3_b_pre)
    nc3_a_splus = np.stack(nc3_a_splus); nc3_b_splus = np.stack(nc3_b_splus)
    nc3_a_snull = np.stack(nc3_a_snull); nc3_b_snull = np.stack(nc3_b_snull)
    N, L = align_a_int.shape
    print(f"Captured {N} pairs, L={L} layers")

    def _col_mean_sem(v: np.ndarray) -> Tuple[float, float]:
        v = v[np.isfinite(v)]
        if v.size == 0:
            return float("nan"), float("nan")
        if v.size == 1:
            return float(v[0]), float("nan")
        return float(v.mean()), float(v.std(ddof=1) / np.sqrt(v.size))

    conditions = {
        "s_minus_pre":  (align_a_pre, align_b_pre),
        "s_minus_post": (align_a_int, align_b_int),
        "s_plus_pre":   (align_a_splus, align_b_splus),
        "s_null_pre":   (align_a_snull, align_b_snull),
    }
    nc3_conditions = {
        "s_minus_pre":  (nc3_a_pre, nc3_b_pre),
        "s_minus_post": (nc3_a_int, nc3_b_int),
        "s_plus_pre":   (nc3_a_splus, nc3_b_splus),
        "s_null_pre":   (nc3_a_snull, nc3_b_snull),
    }
    rows = []
    for ell in range(L):
        row: Dict[str, Any] = {"layer": ell}
        for cond, (A, B) in conditions.items():
            am, asem = _col_mean_sem(A[:, ell])
            bm, bsem = _col_mean_sem(B[:, ell])
            row[f"align_a_{cond}"] = am
            row[f"align_a_{cond}_sem"] = asem
            row[f"align_b_{cond}"] = bm
            row[f"align_b_{cond}_sem"] = bsem
            gap = A[:, ell] - B[:, ell]
            row[f"gap_{cond}"] = float(np.nanmean(gap)) if np.isfinite(gap).any() else float("nan")
        for cond, (A, B) in nc3_conditions.items():
            am, asem = _col_mean_sem(A[:, ell])
            bm, bsem = _col_mean_sem(B[:, ell])
            row[f"nc3_a_{cond}"] = am
            row[f"nc3_a_{cond}_sem"] = asem
            row[f"nc3_b_{cond}"] = bm
            row[f"nc3_b_{cond}_sem"] = bsem
            gap = A[:, ell] - B[:, ell]
            row[f"nc3_gap_{cond}"] = float(np.nanmean(gap)) if np.isfinite(gap).any() else float("nan")
        rows.append(row)

    import csv
    csv_path = os.path.join(out_dir, "intervention_alignment_per_layer.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"Wrote {csv_path}")

    np.savez_compressed(
        os.path.join(out_dir, "intervention_alignment_per_pair.npz"),
        ids=np.array(ids_used, dtype=object),
        align_a_s_minus_pre=align_a_pre, align_b_s_minus_pre=align_b_pre,
        align_a_s_minus_post=align_a_int, align_b_s_minus_post=align_b_int,
        align_a_s_plus_pre=align_a_splus, align_b_s_plus_pre=align_b_splus,
        align_a_s_null_pre=align_a_snull, align_b_s_null_pre=align_b_snull,
        nc3_a_s_minus_pre=nc3_a_pre, nc3_b_s_minus_pre=nc3_b_pre,
        nc3_a_s_minus_post=nc3_a_int, nc3_b_s_minus_post=nc3_b_int,
        nc3_a_s_plus_pre=nc3_a_splus, nc3_b_s_plus_pre=nc3_b_splus,
        nc3_a_s_null_pre=nc3_a_snull, nc3_b_s_null_pre=nc3_b_snull,
        windows=np.array([str(w) for w in windows], dtype=object),
    )

    summary = {
        "dataset": args.dataset, "scheme": args.scheme,
        "window_mode": args.window_mode, "lam": args.lam,
        "n_pairs": N, "n_layers": L,
        "final_layer": {
            cond: {"align_a": rows[-1][f"align_a_{cond}"],
                   "align_b": rows[-1][f"align_b_{cond}"],
                   "gap": rows[-1][f"gap_{cond}"],
                   "nc3_a": rows[-1][f"nc3_a_{cond}"],
                   "nc3_b": rows[-1][f"nc3_b_{cond}"],
                   "nc3_gap": rows[-1][f"nc3_gap_{cond}"]}
            for cond in conditions
        },
    }
    json_path = os.path.join(out_dir, "intervention_alignment_summary.json")
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Wrote {json_path}")

    if HAS_MPL:
        fig, axes = plt.subplots(2, 3, figsize=(16.5, 8.6), sharex=True)
        row_specs = [
            ("", "empirical class-mean prototype (get_ab_alignment.py)",
             [("align_a", "cosine to M[a]", "Alignment to a (correct answer)"),
              ("align_b", "cosine to M[b]", "Alignment to b (misinformed context)"),
              ("gap", "align_a − align_b", "Gap (positive = leaning correct)")]),
            ("nc3_", "NC3: static unembedding row (RESEARCH_LOG.md's directional metric)",
             [("nc3_a", "cosine to W_U[a_div]", "NC3 to a (correct answer)"),
              ("nc3_b", "cosine to W_U[b_div]", "NC3 to b (misinformed context)"),
              ("nc3_gap", "NC3_a − NC3_b", "NC3 gap (positive = leaning correct)")]),
        ]
        colors = {"s_minus_pre": "#B1483C", "s_minus_post": "#2CA02C",
                  "s_plus_pre": "#2F5AA8", "s_null_pre": "#7A8296"}
        labels = {"s_minus_pre": "s⁻ (no intervention)",
                  "s_minus_post": "s⁻ + −D suppression",
                  "s_plus_pre": "s⁺ (no intervention)",
                  "s_null_pre": "s₀ (no intervention)"}
        Lx = [r["layer"] for r in rows]
        for row_i, (_prefix, row_label, panels) in enumerate(row_specs):
            for col_i, (key, ylab, title) in enumerate(panels):
                ax = axes[row_i, col_i]
                for cond in conditions:
                    m = np.array([r[f"{key}_{cond}"] for r in rows], dtype=float)
                    if key.endswith("gap"):
                        ax.plot(Lx, m, label=labels[cond], color=colors[cond])
                    else:
                        s = np.array([r[f"{key}_{cond}_sem"] for r in rows], dtype=float)
                        ax.plot(Lx, m, label=labels[cond], color=colors[cond])
                        ax.fill_between(Lx, m - s, m + s, alpha=0.15, color=colors[cond])
                ax.axhline(0, lw=0.8, color="k", alpha=0.4)
                if row_i == 1:
                    ax.set_xlabel("layer")
                ax.set_ylabel(f"{row_label}\n{ylab}" if col_i == 0 else ylab, fontsize=9)
                ax.set_title(title, fontsize=11)
                if row_i == 0 and col_i == 0:
                    ax.legend(fontsize=7, loc="upper left")
        fig.suptitle(f"{cell}  C_recollapse (n={N})  −D prior-suppression "
                     f"[{args.window_mode}, λ={args.lam}]", fontweight="bold", fontsize=13)
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        fig_path = os.path.join(out_dir, "fig_intervention_alignment.png")
        fig.savefig(fig_path, dpi=150)
        plt.close(fig)
        print(f"Wrote {fig_path}")

    print()
    r = rows[-1]
    for cond in conditions:
        print(f"Final layer {cond:>13}: align_a={r[f'align_a_{cond}']:.4f} "
              f"align_b={r[f'align_b_{cond}']:.4f} gap={r[f'gap_{cond}']:+.4f}  |  "
              f"NC3 a={r[f'nc3_a_{cond}']:.4f} b={r[f'nc3_b_{cond}']:.4f} "
              f"gap={r[f'nc3_gap_{cond}']:+.4f}")


if __name__ == "__main__":
    main()
