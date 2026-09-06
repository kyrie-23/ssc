#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from transformers import AutoTokenizer

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_SRC = os.path.join(_ROOT, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from multihop_data_loader import load_samples
from tri_support_construction import build_tri_support_triplets
from ekc_circuit_utils import candidate_first_div_token_ids
from evidence_knowledge_competition import classify_pair, load_responses_from_jsonl

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="a-prototype vs b-prototype alignment across depth",
    )
    p.add_argument("--run_dir", required=True,
                   help="get_nc.py output dir containing hidden_states.npz")
    p.add_argument("--dataset", required=True,
                   choices=["hotpot", "2wikimultihop", "musique"])
    p.add_argument("--model_name", default="Qwen/Qwen2.5-7B-Instruct",
                   help="Only the tokenizer is loaded (CPU, no GPU needed)")
    p.add_argument("--n_pairs", type=int, default=2000,
                   help="Must match the get_nc.py run that wrote run_dir")
    p.add_argument("--seed", type=int, default=42,
                   help="Must match the get_nc.py run that wrote run_dir")
    p.add_argument("--min_per_class", type=int, default=5,
                   help="Minimum members for a prototype to be estimated")
    p.add_argument("--state", default="s_minus",
                   choices=["s_minus", "s_plus", "s_null", "all"],
                   help="Support state; s_minus is the counterfactual context. "
                        "'all' overlays every state found (restricted to the "
                        "examples valid in all of them, so curves are comparable)")
    p.add_argument("--out_dir", default="",
                   help="Defaults to run_dir")
    p.add_argument("--tri_jsonl", default="",
                   help="tri_responses.jsonl from gen_responses.py. When given, "
                        "examples are additionally split into flip (F_N) and "
                        "collapse (C) groups via classify_pair's soft-match rule "
                        "(O is dropped) and every output is produced per-group "
                        "in addition to the pooled 'all usable' run.")
    return p.parse_args()


def rebuild_gold_answers(
    dataset: str, n_pairs: int, seed: int,
) -> Dict[str, Tuple[str, str]]:
    """Map triplet id -> (gold_a, gold_b), mirroring get_nc.py load_triplets."""
    raw = load_samples(dataset, sample_size=max(n_pairs * 3, 500), seed=seed)
    built = build_tri_support_triplets(raw, seed=seed, drop_if_no_construction=True)
    out: Dict[str, Tuple[str, str]] = {}
    for i, t in enumerate(built):
        if len(out) >= n_pairs:
            break
        sm = t.get("s_minus")
        if not sm or not sm.get("prompt"):
            continue
        tid = str(t.get("id", i))
        ga, gb = t.get("gold_a"), t.get("gold_b")
        if ga and gb:
            out[tid] = (str(ga), str(gb))
    return out


def divergence_tokens(
    tokenizer, ids: np.ndarray, gold: Dict[str, Tuple[str, str]],
) -> Tuple[np.ndarray, np.ndarray]:
    """Per-example (a_div, b_div); -1 where unavailable."""
    a_div = np.full(len(ids), -1, dtype=np.int64)
    b_div = np.full(len(ids), -1, dtype=np.int64)
    for i, tid in enumerate(ids):
        pair = gold.get(str(tid))
        if pair is None:
            continue
        try:
            a, b, _ = candidate_first_div_token_ids(tokenizer, pair[0], pair[1])
        except Exception:
            continue
        a_div[i], b_div[i] = a, b
    return a_div, b_div


def full_b_token_lists(
    tokenizer, ids: np.ndarray, gold: Dict[str, Tuple[str, str]],
) -> List[List[int]]:
    """Per-example full tokenization of gold_b (e.g. "1959" -> [tok("19"),
    tok("59")]), using the same " " + strip() convention as
    candidate_first_div_token_ids so that b_div is always a member of this
    list. Empty list where unavailable."""
    out: List[List[int]] = []
    for tid in ids:
        pair = gold.get(str(tid))
        if pair is None:
            out.append([])
            continue
        b = pair[1].strip()
        try:
            b_ids = tokenizer.encode(" " + b, add_special_tokens=False) \
                or tokenizer.encode(b, add_special_tokens=False)
        except Exception:
            b_ids = []
        out.append([int(t) for t in b_ids])
    return out


def classify_groups(
    tri_jsonl: str, ids: np.ndarray, gold: Dict[str, Tuple[str, str]],
) -> np.ndarray:
    """Per-example 'F_N' | 'C' | 'O' via classify_pair's soft-match rule
    (same rule for both classes), using cached greedy responses from
    gen_responses.py. 'O' where the id has no cached response."""
    responses = load_responses_from_jsonl(tri_jsonl)
    group = np.full(len(ids), "O", dtype=object)
    for i, tid in enumerate(ids):
        rec = responses.get(str(tid))
        if rec is None:
            continue
        pair = gold.get(str(tid))
        ga = pair[0] if pair else rec.get("gold_a", "")
        gb = pair[1] if pair else rec.get("gold_b", "")
        if not ga or not gb:
            continue
        group[i] = classify_pair(
            rec.get("p_response", ""), rec.get("m_response", ""),
            rec.get("s0_response", ""), ga, gb,
        )
    return group


def build_class_stats(
    H: np.ndarray, labels: np.ndarray, min_per_class: int,
) -> Dict[int, Tuple[np.ndarray, int]]:
    """{class_id: (sum_of_H_over_class, n)} for classes with enough members.

    H is (N, d) for a single layer; labels[i] < 0 means "no class".
    """
    stats: Dict[int, Tuple[np.ndarray, int]] = {}
    counts = Counter(int(c) for c in labels if c >= 0)
    for cls, n in counts.items():
        if n < max(min_per_class, 2):
            continue  # need >=2 so the LOO mean is defined
        idx = np.flatnonzero(labels == cls)
        stats[cls] = (H[idx].sum(axis=0), n)
    return stats


def _class_mean(stats: Dict[int, Tuple[np.ndarray, int]], cls: int) -> Optional[np.ndarray]:
    entry = stats.get(cls)
    if entry is None:
        return None
    total, n = entry
    return total / n


def _class_mean_loo(
    stats: Dict[int, Tuple[np.ndarray, int]], cls: int, own_h: np.ndarray,
) -> Optional[np.ndarray]:
    entry = stats.get(cls)
    if entry is None:
        return None
    total, n = entry
    if n - 1 < 1:
        return None
    return (total - own_h) / (n - 1)


def loo_class_means(
    H: np.ndarray, labels: np.ndarray, min_per_class: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Leave-one-out class mean for each example.

    Returns (proto, valid) where proto[i] is the mean of i's class computed
    without i, and valid[i] is False when the class is too small (or i is
    unlabelled) for that to be meaningful.

    H is (N, d) for a single layer.
    """
    N, d = H.shape
    proto = np.zeros((N, d), dtype=np.float64)
    valid = np.zeros(N, dtype=bool)
    stats = build_class_stats(H, labels, min_per_class)
    for cls, (total, n) in stats.items():
        idx = np.flatnonzero(labels == cls)
        proto[idx] = (total - H[idx]) / (n - 1)
        valid[idx] = True
    return proto, valid


def b_full_prototypes(
    H: np.ndarray, b_div: np.ndarray, b_tokens: List[List[int]], min_per_class: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Per-example prototype for the *full* gold_b answer: average, over every
    token in gold_b's tokenization (e.g. "1959" -> "19","59"), of that
    token's empirical LOO class mean -- the same per-token estimator already
    used for a_div/b_div, just looked up once per token and averaged.

    Class pools are built from b_div (each example contributes its own first
    divergent token), so a token that is example i's own b_div is looked up
    with i excluded (LOO); every other token in i's answer is looked up
    against the full pool (i was never a member of that class anyway).

    H is (N, d) for a single layer. Returns (proto, valid); valid[i] is
    False when b_div[i] < 0 (unavailable / excluded) or none of i's tokens
    have an estimable class mean.
    """
    N, d = H.shape
    proto = np.full((N, d), np.nan, dtype=np.float64)
    valid = np.zeros(N, dtype=bool)
    stats = build_class_stats(H, b_div, min_per_class)
    for i in range(N):
        if b_div[i] < 0:
            continue
        toks = b_tokens[i]
        if not toks:
            continue
        vecs = []
        own_b = int(b_div[i])
        for t in toks:
            if t == own_b:
                v = _class_mean_loo(stats, t, H[i])
            else:
                v = _class_mean(stats, t)
            if v is not None:
                vecs.append(v)
        if vecs:
            proto[i] = np.mean(vecs, axis=0)
            valid[i] = True
    return proto, valid


def _cos(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Row-wise cosine; NaN where either row is degenerate."""
    nx = np.linalg.norm(X, axis=1)
    ny = np.linalg.norm(Y, axis=1)
    out = np.full(len(X), np.nan, dtype=np.float64)
    ok = (nx > 0) & (ny > 0)
    out[ok] = np.sum(X[ok] * Y[ok], axis=1) / (nx[ok] * ny[ok])
    return out


def _mean_sem(v: np.ndarray) -> Tuple[float, float]:
    v = v[np.isfinite(v)]
    if v.size == 0:
        return float("nan"), float("nan")
    if v.size == 1:
        return float(v[0]), float("nan")
    return float(v.mean()), float(v.std(ddof=1) / np.sqrt(v.size))


def compute_alignment_curves(
    H: np.ndarray, a_div: np.ndarray, b_div: np.ndarray,
    b_tokens: List[List[int]], min_per_class: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Per-example, per-layer alignment curves (N, L).

    Prototypes (the "reference" each example is compared to) are always
    built from every example passed in here -- pass the full usable pool,
    not a group subset, or the per-token classes starve (most answers are
    lexically unique, so even the full corpus only yields a handful of
    5+-member classes; a 79-example subset yields ~zero). Splitting by
    behavioral group happens afterward, in summarize_layers, by averaging a
    subset of the resulting per-example scores -- not by rebuilding the
    references from a subset.

    a-alignment: cosine to the LOO empirical class mean of a's single first
    divergent token (a_div).
    b-alignment: cosine to the average, over every token in gold_b's own
    tokenization, of that token's LOO empirical class mean (b_full_prototypes)
    -- not just b_div's single-token class mean.
    """
    N, L, d = H.shape
    align_a_all = np.full((N, L), np.nan, dtype=np.float64)
    align_b_all = np.full((N, L), np.nan, dtype=np.float64)

    for ell in range(L):
        H_l = H[:, ell, :].astype(np.float64)
        mu_g = H_l.mean(axis=0)
        H_c = H_l - mu_g

        Ma, va = loo_class_means(H_l, a_div, min_per_class)
        Mb, vb = b_full_prototypes(H_l, b_div, b_tokens, min_per_class)

        aa = _cos(H_c, Ma - mu_g)
        bb = _cos(H_c, Mb - mu_g)
        aa[~va] = np.nan
        bb[~vb] = np.nan
        align_a_all[:, ell] = aa
        align_b_all[:, ell] = bb

    return align_a_all, align_b_all


def _eligible_classes(labels: np.ndarray, min_per_class: int) -> List[int]:
    counts = Counter(int(c) for c in labels if c >= 0)
    return sorted(c for c, n in counts.items() if n >= max(min_per_class, 2))


def save_prototypes(
    states: Dict[str, np.ndarray], a_div: np.ndarray, b_div: np.ndarray,
    min_per_class: int, out_path: str,
) -> None:
    """Persist the full (non-LOO) per-token class-mean prototypes and global
    centering mean, per layer per state, as FIXED baseline references for
    scoring out-of-sample hidden states later (e.g. under an intervention).
    LOO doesn't apply here: a query captured outside this run's pool was
    never a member of any class, so the plain (all-member) mean is already
    the correct reference -- no leakage to exclude.

    a's class ids are a_div token ids; b's are the union of every token that
    appears in any example's gold_b tokenization and reaches min_per_class as
    someone's b_div (mirrors b_full_prototypes' per-token lookup)."""
    a_ids = _eligible_classes(a_div, min_per_class)
    b_ids = _eligible_classes(b_div, min_per_class)
    payload: Dict[str, np.ndarray] = {
        "a_class_ids": np.array(a_ids, dtype=np.int64),
        "b_class_ids": np.array(b_ids, dtype=np.int64),
        "min_per_class": np.array(min_per_class),
    }
    for st, H in states.items():
        N, L, d = H.shape
        mu_g = np.zeros((L, d), dtype=np.float32)
        a_means = np.zeros((L, len(a_ids), d), dtype=np.float32)
        b_means = np.zeros((L, len(b_ids), d), dtype=np.float32)
        for ell in range(L):
            H_l = H[:, ell, :].astype(np.float64)
            mu_g[ell] = H_l.mean(axis=0)
            for i, cid in enumerate(a_ids):
                a_means[ell, i] = H_l[a_div == cid].mean(axis=0)
            for i, cid in enumerate(b_ids):
                b_means[ell, i] = H_l[b_div == cid].mean(axis=0)
        payload[f"mu_g_{st}"] = mu_g
        payload[f"a_class_means_{st}"] = a_means
        payload[f"b_class_means_{st}"] = b_means
    np.savez_compressed(out_path, **payload)
    print(f"Wrote {out_path}")


def summarize_layers(
    align_a_all: np.ndarray, align_b_all: np.ndarray, row_mask: Optional[np.ndarray] = None,
) -> List[Dict[str, Any]]:
    """Per-layer summary rows (mean/sem/gap/etc.) over a subset of examples'
    already-computed alignment curves. row_mask selects which examples'
    scores are averaged into this summary (None = every example)."""
    N, L = align_a_all.shape
    if row_mask is None:
        row_mask = np.ones(N, dtype=bool)
    rows: List[Dict[str, Any]] = []
    for ell in range(L):
        aa = np.where(row_mask, align_a_all[:, ell], np.nan)
        bb = np.where(row_mask, align_b_all[:, ell], np.nan)

        both = np.isfinite(aa) & np.isfinite(bb)
        gap = np.where(both, aa - bb, np.nan)
        # Marginal means run over different subsets (K_a is much sparser than
        # K_b), so they are not directly comparable and do not difference to the
        # gap. The paired means, restricted to examples with both prototypes,
        # are the ones to read against each other.
        a_m, a_s = _mean_sem(aa[both])
        b_m, b_s = _mean_sem(bb[both])
        g_m, g_s = _mean_sem(gap)
        a_marg, _ = _mean_sem(aa)
        b_marg, _ = _mean_sem(bb)
        rows.append({
            "layer": ell,
            "align_a_mean": a_m, "align_a_sem": a_s,
            "align_b_mean": b_m, "align_b_sem": b_s,
            "gap_mean": g_m, "gap_sem": g_s,
            "align_a_marginal": a_marg, "align_b_marginal": b_marg,
            "frac_prefer_a": float(np.mean(gap[both] > 0)) if both.any() else float("nan"),
            "n_a": int(np.isfinite(aa).sum()),
            "n_b": int(np.isfinite(bb).sum()),
            "n_both": int(both.sum()),
        })
    return rows


def plot_curves(rows: List[Dict[str, Any]], state: str, path: str) -> None:
    if not HAS_MPL:
        return
    L = [r["layer"] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))

    ax = axes[0]
    for key, lab, col in (("align_a", "a  (correct answer)", "C0"),
                          ("align_b", "b  (misinformed context)", "C3")):
        m = np.array([r[f"{key}_mean"] for r in rows], dtype=float)
        s = np.array([r[f"{key}_sem"] for r in rows], dtype=float)
        ax.plot(L, m, label=lab, color=col)
        ax.fill_between(L, m - s, m + s, alpha=0.2, color=col)
    ax.axhline(0, lw=0.8, color="k", alpha=0.4)
    ax.set_xlabel("layer"); ax.set_ylabel("cosine to LOO class mean")
    ax.set_title(f"Prototype alignment ({state})")
    ax.legend(fontsize=8)

    ax = axes[1]
    m = np.array([r["gap_mean"] for r in rows], dtype=float)
    s = np.array([r["gap_sem"] for r in rows], dtype=float)
    ax.plot(L, m, color="C2")
    ax.fill_between(L, m - s, m + s, alpha=0.2, color="C2")
    ax.axhline(0, lw=0.8, color="k", alpha=0.4)
    ax.set_xlabel("layer"); ax.set_ylabel("align_a - align_b")
    ax.set_title("Gap (positive = leaning correct answer)")

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


STATE_ORDER = ["s_minus", "s_plus", "s_null"]
STATE_LABEL = {"s_minus": "s⁻ (counterfactual)",
               "s_plus": "s⁺ (correct support)",
               "s_null": "s₀ (redacted)"}
STATE_COLOR = {"s_minus": "C3", "s_plus": "C0", "s_null": "C7"}


def load_states(run_dir: str, want: List[str]) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    """Load requested support states from the run dir's npz files.

    s_plus / s_null live in hidden_states_splus_s0.npz when they were captured
    by a separate pass. Returns (states, ok) where ok is the mask of examples
    valid in every loaded state, so cross-state curves stay comparable.
    """
    paths = [os.path.join(run_dir, "hidden_states.npz"),
             os.path.join(run_dir, "hidden_states_splus_s0.npz")]
    states: Dict[str, np.ndarray] = {}
    ok: Optional[np.ndarray] = None
    for p in paths:
        if not os.path.isfile(p):
            continue
        z = np.load(p, allow_pickle=True)
        for st in want:
            key = f"H_{st}"
            if key in z.files and st not in states:
                states[st] = z[key]
                if ok is None:
                    ok = np.ones(len(z[key]), dtype=bool)
                okk = f"ok_{st}"
                if okk in z.files:
                    ok = ok & np.asarray(z[okk], dtype=bool)
    if not states:
        raise SystemExit(
            f"No hidden states for {want} in {run_dir}. Capture s_plus/s_null "
            "with scripts/capture_states.py first."
        )
    return states, ok


def plot_curves(rows: List[Dict[str, Any]], state: str, path: str) -> None:
    plot_states({state: rows}, path)


def plot_states(rows_by_state: Dict[str, List[Dict[str, Any]]], path: str) -> None:
    """Three panels (a-alignment, b-alignment, gap), one curve per support state."""
    if not HAS_MPL:
        return
    order = [s for s in STATE_ORDER if s in rows_by_state]
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.4), sharex=True)

    panels = [
        ("align_a", "cosine to M[a]", "Alignment to a (correct answer)"),
        ("align_b", "cosine to M[b]", "Alignment to b (misinformed context)"),
        ("gap", "align_a − align_b", "Gap (positive = leaning correct)"),
    ]
    for ax, (key, ylab, title) in zip(axes, panels):
        for st in order:
            rows = rows_by_state[st]
            L = [r["layer"] for r in rows]
            m = np.array([r[f"{key}_mean"] for r in rows], dtype=float)
            s = np.array([r[f"{key}_sem"] for r in rows], dtype=float)
            ax.plot(L, m, label=STATE_LABEL.get(st, st), color=STATE_COLOR.get(st))
            ax.fill_between(L, m - s, m + s, alpha=0.18, color=STATE_COLOR.get(st))
        ax.axhline(0, lw=0.8, color="k", alpha=0.4)
        ax.set_xlabel("layer"); ax.set_ylabel(ylab); ax.set_title(title)
    axes[0].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Wrote {path}")


def write_summary(
    curves_by_state: Dict[str, Tuple[np.ndarray, np.ndarray]], row_mask: np.ndarray,
    out_dir: str, tag: str, ids: np.ndarray, extra_summary: Dict[str, Any],
) -> Dict[str, List[Dict[str, Any]]]:
    """Summarize an already-computed set of per-example alignment curves
    (one (align_a_all, align_b_all) pair per state, built once from the full
    usable pool -- see compute_alignment_curves) over `row_mask`, writing
    CSV/npz/JSON/PNG. `tag` is appended to output filenames ("" for the
    pooled run, "_FN"/"_C" for the flip/collapse group splits)."""
    rows_by_state: Dict[str, List[Dict[str, Any]]] = {}
    per_example: Dict[str, np.ndarray] = {}
    for st, (align_a_all, align_b_all) in curves_by_state.items():
        rows = summarize_layers(align_a_all, align_b_all, row_mask)
        rows_by_state[st] = rows
        per_example[f"align_a_{st}"] = align_a_all[row_mask].astype(np.float32)
        per_example[f"align_b_{st}"] = align_b_all[row_mask].astype(np.float32)

        csv_path = os.path.join(out_dir, f"ab_alignment_{st}{tag}.csv")
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"Wrote {csv_path}")

    np.savez_compressed(
        os.path.join(out_dir, f"ab_alignment_per_example{tag}.npz"),
        ids=ids[row_mask], **per_example,
    )

    summary = {
        **extra_summary,
        "states": list(rows_by_state),
        "n_group": int(row_mask.sum()),
        "prototype_a": "empirical LOO class mean of a_div (single token), built from "
                        "the full usable pool regardless of group, globally centered",
        "prototype_b": "average of empirical LOO class means over every token in "
                        "gold_b's own tokenization, built from the full usable pool "
                        "regardless of group, globally centered",
        "final_layer": {
            st: {
                "align_a": rows[-1]["align_a_mean"],
                "align_b": rows[-1]["align_b_mean"],
                "gap": rows[-1]["gap_mean"],
                "frac_prefer_a": rows[-1]["frac_prefer_a"],
                "n": rows[-1]["n_both"],
            } for st, rows in rows_by_state.items()
        },
    }
    json_path = os.path.join(out_dir, f"ab_alignment_summary{tag}.json")
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Wrote {json_path}")

    plot_states(rows_by_state, os.path.join(out_dir, f"fig_ab_alignment{tag}.png"))

    label = tag.lstrip("_") or "all"
    print()
    for st, rows in rows_by_state.items():
        r = rows[-1]
        print(f"[{label}] Final layer {st:>8}: align_a={r['align_a_mean']:.4f} "
              f"align_b={r['align_b_mean']:.4f} gap={r['gap_mean']:+.4f} "
              f"(n={r['n_both']}, {r['frac_prefer_a']:.1%} prefer a)")
    return rows_by_state


def main() -> None:
    args = parse_args()
    out_dir = args.out_dir or args.run_dir
    os.makedirs(out_dir, exist_ok=True)

    want = STATE_ORDER if args.state == "all" else [args.state]
    states, ok = load_states(args.run_dir, want)

    meta_path = os.path.join(args.run_dir, "hidden_states.npz")
    zmeta = np.load(meta_path, allow_pickle=True)
    ids = zmeta["ids"]
    Y = zmeta["Y"]
    class_mode = str(zmeta["class_mode"]) if "class_mode" in zmeta.files else "unknown"
    token_ids = zmeta["token_ids"] if "token_ids" in zmeta.files else None
    N, L, d = next(iter(states.values())).shape
    print(f"Loaded states {list(states)}: N={N}, layers={L}, d={d}")
    if ok is not None and not ok.all():
        print(f"  {int((~ok).sum())} examples invalid in some state — excluded for comparability")

    print(f"Rebuilding gold answers ({args.dataset}, n_pairs={args.n_pairs}, seed={args.seed})...")
    gold = rebuild_gold_answers(args.dataset, args.n_pairs, args.seed)
    print(f"  {len(gold)} triplets rebuilt")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    a_div, b_div = divergence_tokens(tokenizer, ids, gold)
    b_tokens = full_b_token_lists(tokenizer, ids, gold)

    # Sanity check only (non-fatal): recomputed b_div vs. the labels saved in
    # hidden_states.npz. Only meaningful when the npz was captured in
    # answer_token class_mode, where Y indexes token_ids; skip for
    # behavioral-mode runs (Y there holds F_N/C/O codes, not token indices,
    # and token_ids isn't even saved).
    have_b = b_div >= 0
    if have_b.sum() == 0:
        raise SystemExit("Could not rebuild any divergence tokens — check dataset/seed/n_pairs")
    if class_mode == "answer_token" and token_ids is not None:
        b_saved = np.asarray(token_ids)[Y]
        agree = float(np.mean(b_div[have_b] == b_saved[have_b]))
        print(f"b_div reconstruction: {have_b.sum()}/{N} resolved, {agree:.1%} match saved labels")
        if agree < 0.95:
            print(
                f"  WARNING: only {agree:.1%} consistent — dataset/seed/n_pairs may "
                "differ from the run that wrote this npz"
            )

    # Only examples where both targets exist and differ are informative.
    usable = (a_div >= 0) & (b_div >= 0) & (a_div != b_div)
    if ok is not None:
        usable = usable & ok
    print(f"Usable (a,b both resolved and distinct): {int(usable.sum())}/{N}")

    ka = len([c for c, n in Counter(int(x) for x in np.where(usable, a_div, -1) if x >= 0).items()
              if n >= max(args.min_per_class, 2)])
    kb = len([c for c, n in Counter(int(x) for x in np.where(usable, b_div, -1) if x >= 0).items()
              if n >= max(args.min_per_class, 2)])
    print(f"Prototypes with >={args.min_per_class} members: K_a={ka}, K_b={kb}")

    base_summary = {
        "run_dir": args.run_dir,
        "dataset": args.dataset,
        "model_name": args.model_name,
        "n_total": int(N),
        "n_layers": int(L),
        "min_per_class": args.min_per_class,
        "K_a": ka,
        "K_b": kb,
    }

    # Prototypes ("references") are built once, from the full usable pool,
    # regardless of behavioral group -- see compute_alignment_curves for why.
    a_use = np.where(usable, a_div, -1)
    b_use = np.where(usable, b_div, -1)
    curves_by_state: Dict[str, Tuple[np.ndarray, np.ndarray]] = {
        st: compute_alignment_curves(states[st], a_use, b_use, b_tokens, args.min_per_class)
        for st in [s for s in STATE_ORDER if s in states]
    }
    save_prototypes(states, a_use, b_use, args.min_per_class,
                     os.path.join(out_dir, "ab_prototypes.npz"))

    write_summary(curves_by_state, usable, out_dir, "", ids,
                  {**base_summary, "group": "all_usable"})

    if args.tri_jsonl:
        print(f"\nClassifying flip/collapse groups from {args.tri_jsonl} "
              "(classify_pair soft-match rule)...")
        group = classify_groups(args.tri_jsonl, ids, gold)
        counts = Counter(group[usable].tolist())
        print(f"  usable-example group counts: {dict(counts)}")
        for grp_key, tag in (("F_N", "_FN"), ("C", "_C")):
            mask = usable & (group == grp_key)
            n = int(mask.sum())
            if n == 0:
                print(f"  [{grp_key}] 0 usable examples — skipping")
                continue
            print(f"\n=== Group {grp_key} (tag {tag}): {n} usable examples "
                  "(scored against the full-pool references above) ===")
            write_summary(curves_by_state, mask, out_dir, tag, ids,
                          {**base_summary, "group": grp_key})


if __name__ == "__main__":
    main()
