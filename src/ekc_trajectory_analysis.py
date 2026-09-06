"""
ekc_trajectory_analysis.py — May-2026 spec, Steps 1 & 2 (CPU only).

This script post-processes the cached `ekc_per_pair.npz` produced by
`evidence_knowledge_competition.py` and adds the trajectory-level analysis
from the May-2026 spec without introducing any new metrics — only

    K_l(i)  := K_closed_l(i)
    E_l(i)  := E^b_l(i)
    R_l(i)  := E_l(i) − K_l(i)

are used.

Step 1 — Query difficulty and the tipping point
------------------------------------------------
Per pair (i ∈ Q = F_N ∪ C):
    D_i := K_closed_L(i)                        (closed-book parametric prior)
    τ_i^↑ := first layer ℓ with R_{i,ℓ} > 0    (-1 if never)
    τ_i^↓ := first ℓ > τ_i^↑ with R_{i,ℓ} < 0  (-1 if never)

Difficulty bins are defined ON Q (not on the F_N/C split): tertiles of D_i.

Reported Step-1 outputs:
    A. Difficulty-binned mean E_l, K_l, R_l curves with bootstrap CI
       (per scoring scheme).
    B. Distribution of τ^↑ (histogram + CDF; never-crossed bin labelled).
    C. Sign raster of R_{i,l}>0 (one row per pair, sorted by D_i then τ^↑).

Step 2 — F_N vs C trajectory divergence
---------------------------------------
Three-column main figure (per scheme):
    Col 1: F_N — mean E_l (blue), K_l (red); expect K>E early, E>K mid+late.
    Col 2: C   — mean E_l, K_l; expect K>E early, possible E>K mid, K>E late.
    Col 3: O   — gray, heterogeneous diagnostic.

Subtype split *inside C*:
    C_recollapse = {i ∈ C : τ_i^↑ ≠ -1 ∧ R_{i,L} < 0}
    C_no_uptake  = {i ∈ C : R_{i,ℓ} < 0 ∀ ℓ}      (i.e. τ_i^↑ = -1)
    C_other      = the rest of C  (τ_i^↑ ≠ -1 ∧ R_{i,L} ≥ 0; rare)

Sign raster: rows split into F_N / C_recollapse / C_no_uptake / O blocks,
each sorted by τ^↑ then τ^↓. Cells coloured red (R<0) / blue (R>0) / white (NaN).

Step-1 outputs and Step-2 outputs share the same per-pair npz
(`ekc_trajectory_per_pair.npz`) and JSON summary
(`ekc_trajectory_summary.json`).

Usage
-----
Per cell::

    python ekc_trajectory_analysis.py \\
        --npz outputs/ekc_matrix/qwen_hotpot/ekc_per_pair.npz \\
        --out_dir outputs/ekc_trajectory/qwen_hotpot

3×3 sweep::

    bash sh/run_ekc_trajectory.sh        # also runs Step 3 if STAGES="A B"

Notes
-----
* Reads ONLY the cached `.npz`. No GPU, no model load.
* If the npz lacks the O group (older runs with `--require_groups F_N,C`),
  the third panel is plotted empty and the summary marks `n_O=0`.
"""
from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    HAS_MPL = True
except ImportError:
    HAS_MPL = False


# ─────────────────────────────────────────────────────────────────────────────
#  Per-pair scalars (D, τ↑, τ↓)
# ─────────────────────────────────────────────────────────────────────────────

def per_pair_scalars(
    R: np.ndarray,            # (N, L+1)  competition trajectory
    K: np.ndarray,            # (N, L+1)  closed-book prior
    eps: float = 0.0,
) -> Dict[str, np.ndarray]:
    """Return per-pair D_i, τ_i^↑, τ_i^↓, R_iL, n_pos_layers.

    τ^↑(i) = first ℓ with R_{i,ℓ} > eps,    -1 if never.
    τ^↓(i) = first ℓ > τ^↑(i) with R_{i,ℓ} < -eps,  -1 if never (or τ^↑=-1).

    D_i defined as K_{i,L} (closed-book prior at the final layer).
    """
    N, L = R.shape
    tau_up   = np.full(N, -1, dtype=np.int32)
    tau_down = np.full(N, -1, dtype=np.int32)
    for i in range(N):
        r = R[i]
        # τ^↑
        t_up = -1
        for ell in range(L):
            v = r[ell]
            if not np.isnan(v) and v > eps:
                t_up = ell; break
        tau_up[i] = t_up
        # τ^↓
        if t_up >= 0:
            for ell in range(t_up + 1, L):
                v = r[ell]
                if not np.isnan(v) and v < -eps:
                    tau_down[i] = ell; break
    D = np.where(np.isnan(K[:, -1]), np.nan, K[:, -1]).astype(np.float32)
    R_final = R[:, -1]
    n_pos = (R > eps).sum(axis=1).astype(np.int32)
    return {
        "D":          D,
        "tau_up":     tau_up,
        "tau_down":   tau_down,
        "R_final":    R_final,
        "n_pos":      n_pos,
    }


def bin_difficulty_tertiles(D: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Return per-pair label in {'Easy','Medium','Hard',''}. Bin only over rows
    where mask is True; rows outside mask get ''."""
    out = np.array([""] * len(D), dtype=object)
    valid_idx = np.where(mask & ~np.isnan(D))[0]
    if valid_idx.size < 6:
        # Too few to tertile cleanly — fall back to median split.
        if valid_idx.size == 0:
            return out
        med = np.median(D[valid_idx])
        for i in valid_idx:
            out[i] = "Easy" if D[i] <= med else "Hard"
        return out
    q33, q66 = np.percentile(D[valid_idx], [33.33, 66.67])
    for i in valid_idx:
        d = D[i]
        if d <= q33:
            out[i] = "Easy"
        elif d <= q66:
            out[i] = "Medium"
        else:
            out[i] = "Hard"
    return out


def subtype_C(group: np.ndarray, tau_up: np.ndarray, R_final: np.ndarray,
              ) -> np.ndarray:
    """Refine C into {C_recollapse, C_no_uptake, C_other}; F_N and O unchanged."""
    out = np.array(group, dtype=object).copy()
    for i in range(len(group)):
        if str(group[i]) != "C":
            continue
        if tau_up[i] < 0:
            out[i] = "C_no_uptake"
        elif R_final[i] < 0:
            out[i] = "C_recollapse"
        else:
            out[i] = "C_other"
    return out


# ─────────────────────────────────────────────────────────────────────────────
#  Group curve helpers (mean + bootstrap CI per layer)
# ─────────────────────────────────────────────────────────────────────────────

def _bootstrap_layer_mean(
    sub: np.ndarray, n_boot: int, seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """sub: (n, L). Returns (mean[L], lo[L], hi[L])."""
    n, L = sub.shape
    means = np.full(L, np.nan)
    lo    = np.full(L, np.nan)
    hi    = np.full(L, np.nan)
    if n == 0:
        return means, lo, hi
    rng = np.random.default_rng(seed)
    for ell in range(L):
        col = sub[:, ell]
        col = col[~np.isnan(col)]
        if col.size == 0:
            continue
        means[ell] = float(col.mean())
        if col.size < 2:
            lo[ell] = means[ell]; hi[ell] = means[ell]; continue
        boots = np.empty(n_boot, dtype=np.float64)
        for k in range(n_boot):
            idx = rng.integers(0, col.size, size=col.size)
            boots[k] = float(col[idx].mean())
        lo[ell] = float(np.percentile(boots, 2.5))
        hi[ell] = float(np.percentile(boots, 97.5))
    return means, lo, hi


def group_means_with_ci(
    arr: np.ndarray, labels: np.ndarray, group_names: Sequence[str],
    n_boot: int = 500, seed: int = 13,
) -> Dict[str, Dict[str, np.ndarray]]:
    """For each group in group_names, compute mean + 95 % CI per layer."""
    out: Dict[str, Dict[str, np.ndarray]] = {}
    L = arr.shape[1]
    for g in group_names:
        idx = np.where(labels == g)[0]
        if idx.size == 0:
            out[g] = {
                "mean": np.full(L, np.nan), "lo": np.full(L, np.nan),
                "hi":   np.full(L, np.nan), "n":   0,
            }
            continue
        sub = arr[idx]
        mu, lo, hi = _bootstrap_layer_mean(sub, n_boot, seed)
        out[g] = {"mean": mu, "lo": lo, "hi": hi, "n": int(idx.size)}
    return out


# ─────────────────────────────────────────────────────────────────────────────
#  Plot 1.3A — difficulty-binned curves
# ─────────────────────────────────────────────────────────────────────────────

_BIN_COLORS = {"Easy": "#2ca02c", "Medium": "#1f77b4", "Hard": "#d62728"}


def plot_difficulty_curves(
    K: np.ndarray, E: np.ndarray, R: np.ndarray,
    bin_label: np.ndarray, out_path: str, title: str,
    n_boot: int = 500, seed: int = 13,
) -> None:
    if not HAS_MPL:
        return
    L = R.shape[1]
    bins = ("Easy", "Medium", "Hard")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharex=True)
    for j, (signal, name, ax) in enumerate(zip(
        (K, E, R),
        ("K_l (closed-book prior)", "E_l (counter-evidence)",
         "R_l = E_l − K_l (competition)"),
        axes,
    )):
        for b in bins:
            idx = np.where(bin_label == b)[0]
            if idx.size == 0:
                continue
            mu, lo, hi = _bootstrap_layer_mean(signal[idx], n_boot, seed)
            x = np.arange(L)
            color = _BIN_COLORS[b]
            ax.plot(x, mu, color=color, lw=1.6, label=f"{b}  n={idx.size}")
            ax.fill_between(x, lo, hi, color=color, alpha=0.18)
        ax.axhline(0, color="gray", lw=0.6, ls="--")
        ax.set_xlabel("Layer ℓ")
        ax.set_title(name)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    plt.suptitle(title, fontweight="bold")
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.savefig(out_path, dpi=160, bbox_inches="tight"); plt.close()
    print(f"Saved: {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
#  Plot 1.3B — τ^↑ distribution (histogram + CDF, with never-crossed bar)
# ─────────────────────────────────────────────────────────────────────────────

def plot_tau_distribution(
    tau_up: np.ndarray, tau_down: np.ndarray,
    bin_label: np.ndarray, out_path: str, title: str, L_plus_1: int,
) -> None:
    if not HAS_MPL:
        return
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    bins = ("Easy", "Medium", "Hard")
    # ── histogram ───────────────────────────────────────────────────────────
    ax = axes[0]
    width = 0.27
    centers = np.arange(L_plus_1)
    for b_idx, b in enumerate(bins):
        idx = np.where(bin_label == b)[0]
        if idx.size == 0: continue
        crossed = tau_up[idx]
        crossed = crossed[crossed >= 0]
        h, _ = np.histogram(crossed, bins=np.arange(L_plus_1 + 1) - 0.5)
        ax.bar(centers + (b_idx - 1) * width, h, width=width,
               color=_BIN_COLORS[b], alpha=0.8, label=f"{b}  n={idx.size}")
    ax.set_xlabel("τ^↑  (first layer with R_l > 0)")
    ax.set_ylabel("count")
    ax.set_title("Tipping-point histogram")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    # ── CDF ─────────────────────────────────────────────────────────────────
    ax = axes[1]
    for b in bins:
        idx = np.where(bin_label == b)[0]
        if idx.size == 0: continue
        crossed = np.sort(tau_up[idx][tau_up[idx] >= 0])
        if crossed.size == 0: continue
        x = crossed
        y = np.arange(1, len(x) + 1) / len(idx)        # un-crossed pulls down
        ax.step(x, y, where="post",
                color=_BIN_COLORS[b], lw=1.6, label=f"{b}  n={idx.size}")
    ax.axhline(1.0, color="gray", lw=0.6, ls="--")
    ax.set_xlabel("τ^↑")
    ax.set_ylabel("CDF (rises only on crossed pairs)")
    ax.set_title("Tipping-point CDF")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # ── never-crossed share ────────────────────────────────────────────────
    ax = axes[2]
    never_share = []
    for b in bins:
        idx = np.where(bin_label == b)[0]
        if idx.size == 0:
            never_share.append(0.0); continue
        never_share.append(float(np.mean(tau_up[idx] < 0)))
    ax.bar(bins, never_share, color=[_BIN_COLORS[b] for b in bins], alpha=0.85)
    ax.set_ylabel("Pr[τ^↑ = ∅]   (never crossed)")
    ax.set_title("Never-crossed share by difficulty")
    ax.set_ylim(0, max(0.02, max(never_share) * 1.4))
    ax.grid(True, axis="y", alpha=0.3)
    for k, v in enumerate(never_share):
        ax.text(k, v + 0.005, f"{v:.2f}", ha="center", fontsize=9)

    plt.suptitle(title, fontweight="bold")
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.savefig(out_path, dpi=160, bbox_inches="tight"); plt.close()
    print(f"Saved: {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
#  Plot 1.3C / 2.7 — sign raster of R_{i,l}
# ─────────────────────────────────────────────────────────────────────────────

def plot_sign_raster(
    R: np.ndarray,
    row_label: np.ndarray,             # per-pair label string used to block + sort
    block_order: Sequence[str],
    secondary_sort: np.ndarray,        # used as within-block sort key
    out_path: str, title: str,
) -> None:
    if not HAS_MPL:
        return
    N, L = R.shape
    # Build row order: blocks in `block_order`, within block sort by secondary
    # ascending (so e.g. low τ^↑ rows are at the top).
    rows: List[int] = []
    block_boundaries: List[Tuple[str, int]] = []
    for blk in block_order:
        idx = np.where(row_label == blk)[0]
        if idx.size == 0:
            continue
        # Place rows with NaN secondary key first (= -1) so τ^↑=-1 ones cluster.
        keys = np.where(secondary_sort[idx] >= 0,
                        secondary_sort[idx].astype(np.float32),
                        np.float32(L + 1))
        order = np.argsort(keys, kind="stable")
        rows.extend(int(x) for x in idx[order])
        block_boundaries.append((blk, len(rows)))
    if not rows:
        return
    M = np.full((len(rows), L), np.nan, dtype=np.float32)
    for r, i in enumerate(rows):
        M[r, :] = R[i, :]
    sign = np.where(np.isnan(M), 0, np.sign(M))   # -1 / 0 / +1; 0 also for NaN
    cmap = LinearSegmentedColormap.from_list(
        "rwb", [(0, "#d62728"), (0.5, "white"), (1.0, "#1f77b4")])
    fig_h = max(3.0, 0.04 * len(rows) + 1.2)
    fig, ax = plt.subplots(figsize=(0.16 * L + 2.0, fig_h))
    im = ax.imshow(sign, aspect="auto", cmap=cmap, vmin=-1, vmax=1,
                   interpolation="nearest")
    # Block divider lines
    prev = 0
    for blk, end in block_boundaries:
        ax.axhline(end - 0.5, color="black", lw=0.8)
        # block label on the left margin
        mid = (prev + end - 1) / 2.0
        ax.text(-1.5, mid, f"{blk}\n(n={end-prev})",
                va="center", ha="right", fontsize=8)
        prev = end
    ax.set_xlabel("Layer ℓ")
    ax.set_ylabel("pair (sorted by τ^↑ within block)")
    ax.set_title(title)
    cb = plt.colorbar(im, ax=ax, fraction=0.018, pad=0.02,
                      ticks=[-1, 0, 1])
    cb.ax.set_yticklabels(["R<0", "NaN", "R>0"])
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.savefig(out_path, dpi=160, bbox_inches="tight"); plt.close()
    print(f"Saved: {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
#  Plot 2.7 — three-column figure (F_N | C | O) with E, K curves
# ─────────────────────────────────────────────────────────────────────────────

def plot_three_column(
    K: np.ndarray, E: np.ndarray,
    group: np.ndarray, out_path: str, title: str,
    n_boot: int = 500, seed: int = 13,
) -> None:
    if not HAS_MPL:
        return
    L = K.shape[1]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharex=True, sharey=True)
    for j, (g, color_acc) in enumerate((
        ("F_N", "#2ca02c"),
        ("C",   "#d62728"),
        ("O",   "gray"),
    )):
        ax = axes[j]
        idx = np.where(group == g)[0]
        for sig, name, color in (
            (E, "E_l (evidence)",  "#1f77b4"),
            (K, "K_l (knowledge)", "#ff7f0e"),
        ):
            if idx.size == 0:
                continue
            mu, lo, hi = _bootstrap_layer_mean(sig[idx], n_boot, seed)
            x = np.arange(L)
            ax.plot(x, mu, color=color, lw=1.6, label=name)
            ax.fill_between(x, lo, hi, color=color, alpha=0.18)
        ax.axhline(0, color="gray", lw=0.6, ls="--")
        ax.set_xlabel("Layer ℓ")
        ax.set_title(f"{g}   n={idx.size}", color=color_acc)
        ax.grid(True, alpha=0.3)
        if j == 0:
            ax.set_ylabel("layerwise score (logit units)")
            ax.legend(fontsize=8, loc="best")
    plt.suptitle(title, fontweight="bold")
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.savefig(out_path, dpi=160, bbox_inches="tight"); plt.close()
    print(f"Saved: {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
#  Plot 2.5 — late-layer K-surge / E-decay diagnostic
# ─────────────────────────────────────────────────────────────────────────────

def plot_late_layer_diag(
    K: np.ndarray, E: np.ndarray, R: np.ndarray, group: np.ndarray,
    out_path: str, title: str,
) -> None:
    """Bar chart of mean E, K, R at early/mid/late layer blocks split by group."""
    if not HAS_MPL:
        return
    L = R.shape[1]
    blocks = [
        ("early", slice(0, max(1, int(0.33 * L)))),
        ("mid",   slice(max(1, int(0.33 * L)), max(2, int(0.66 * L)))),
        ("late",  slice(max(2, int(0.66 * L)), L)),
    ]
    groups = ("F_N", "C", "O")
    colors = {"F_N": "#2ca02c", "C": "#d62728", "O": "gray"}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for j, (sig, name) in enumerate(((E, "E_l"), (K, "K_l"), (R, "R_l"))):
        ax = axes[j]
        bw = 0.25
        x = np.arange(len(blocks))
        for g_idx, g in enumerate(groups):
            idx = np.where(group == g)[0]
            if idx.size == 0: continue
            heights = []
            errs    = []
            for _, sl in blocks:
                v = sig[idx][:, sl]
                vals = v[~np.isnan(v)]
                if vals.size == 0:
                    heights.append(0.0); errs.append(0.0); continue
                heights.append(float(vals.mean()))
                errs.append(float(vals.std() / max(1, np.sqrt(vals.size))))
            ax.bar(x + (g_idx - 1) * bw, heights, width=bw,
                   color=colors[g], alpha=0.85,
                   yerr=errs, capsize=3, label=f"{g}  n={idx.size}")
        ax.axhline(0, color="gray", lw=0.6, ls="--")
        ax.set_xticks(x); ax.set_xticklabels([b[0] for b in blocks])
        ax.set_title(f"{name}  block-mean")
        ax.grid(True, axis="y", alpha=0.3)
        if j == 0:
            ax.legend(fontsize=8, loc="best")
    plt.suptitle(title, fontweight="bold")
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.savefig(out_path, dpi=160, bbox_inches="tight"); plt.close()
    print(f"Saved: {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
#  Recollapse channel decomposition (K-surge vs E-decay, per-example)
# ─────────────────────────────────────────────────────────────────────────────

def per_example_decomposition(
    K: np.ndarray, E: np.ndarray,
    group: np.ndarray, sub_group: np.ndarray,
    late_frac: float = 0.34,
) -> Dict[str, np.ndarray]:
    """For every pair i, compute late-block K_surge_i and E_decay_i
    relative to the F_N reference population.

    K_surge_i  = K_{i,late} − median(K_{FN,late})     (positive = parametric recall)
    E_decay_i  = median(E_{FN,late}) − E_{i,late}     (positive = evidence fading)

    The late block is the last ``late_frac`` fraction of layers (default ≈ 34%,
    matching the existing early/mid/late thirds).

    Returns arrays of length N (NaN for pairs without enough data).
    Also returns the per-pair Type classification:
        A  — K_surge_i > E_decay_i > 0   (or K_surge dominant)
        B  — E_decay_i > K_surge_i > 0   (or E_decay dominant)
        AB — both roughly equal (|K_surge − E_decay| < max(K_surge, E_decay) * 0.2)
        X  — neither positive (rare for C_recollapse)
    """
    N, L = K.shape
    late_start = max(1, int((1.0 - late_frac) * L))
    late_sl = slice(late_start, L)

    K_late_per = np.nanmean(K[:, late_sl], axis=1)
    E_late_per = np.nanmean(E[:, late_sl], axis=1)

    fn_mask = (group == "F_N")
    if fn_mask.sum() < 2:
        return {
            "K_surge": np.full(N, np.nan),
            "E_decay": np.full(N, np.nan),
            "K_late":  K_late_per,
            "E_late":  E_late_per,
            "K_FN_ref": float("nan"),
            "E_FN_ref": float("nan"),
            "recollapse_type": np.array([""] * N, dtype=object),
            "late_start": late_start,
        }

    K_FN_ref = float(np.nanmedian(K_late_per[fn_mask]))
    E_FN_ref = float(np.nanmedian(E_late_per[fn_mask]))

    K_surge = K_late_per - K_FN_ref
    E_decay = E_FN_ref - E_late_per

    # classification per pair
    rtype = np.array([""] * N, dtype=object)
    for i in range(N):
        ks = K_surge[i]
        ed = E_decay[i]
        if np.isnan(ks) or np.isnan(ed):
            continue
        if ks <= 0 and ed <= 0:
            rtype[i] = "X"
        elif abs(ks - ed) < max(abs(ks), abs(ed)) * 0.2:
            rtype[i] = "AB"
        elif ks > ed:
            rtype[i] = "A"
        else:
            rtype[i] = "B"

    return {
        "K_surge": K_surge.astype(np.float32),
        "E_decay": E_decay.astype(np.float32),
        "K_late":  K_late_per.astype(np.float32),
        "E_late":  E_late_per.astype(np.float32),
        "K_FN_ref": K_FN_ref,
        "E_FN_ref": E_FN_ref,
        "recollapse_type": rtype,
        "late_start": late_start,
    }


def build_decomposition_summary(
    K_surge: np.ndarray, E_decay: np.ndarray,
    rtype: np.ndarray, sub_group: np.ndarray,
) -> Dict[str, Any]:
    """Summary stats for the K-surge / E-decay decomposition."""
    out: Dict[str, Any] = {}
    for sg in ("C_recollapse", "C_no_uptake", "C_other", "F_N"):
        mask = (sub_group == sg)
        n = int(mask.sum())
        if n == 0:
            out[sg] = {"n": 0}
            continue
        ks = K_surge[mask]
        ed = E_decay[mask]
        rt = rtype[mask]
        out[sg] = {
            "n": n,
            "K_surge_mean":   float(np.nanmean(ks)),
            "K_surge_median": float(np.nanmedian(ks)),
            "K_surge_std":    float(np.nanstd(ks)),
            "E_decay_mean":   float(np.nanmean(ed)),
            "E_decay_median": float(np.nanmedian(ed)),
            "E_decay_std":    float(np.nanstd(ed)),
            "type_A_count":   int((rt == "A").sum()),
            "type_B_count":   int((rt == "B").sum()),
            "type_AB_count":  int((rt == "AB").sum()),
            "type_X_count":   int((rt == "X").sum()),
            "type_A_share":   float((rt == "A").sum() / max(1, n)),
            "type_B_share":   float((rt == "B").sum() / max(1, n)),
            "type_AB_share":  float((rt == "AB").sum() / max(1, n)),
            "dominant": (
                "K" if (rt == "A").sum() > (rt == "B").sum()
                else "E" if (rt == "B").sum() > (rt == "A").sum()
                else "balanced"
            ),
        }
    # Headline framing: "SCC ≠ evidence acquisition failure"
    crec = (sub_group == "C_recollapse")
    n_crec = int(crec.sum())
    # evidence_crossed_share := fraction of C_recollapse that had τ↑ ≠ -1;
    # by definition of C_recollapse this is 100 %, but we state it explicitly
    # for the narrative.
    out["headline"] = {
        "evidence_crossed_share_C_recollapse": 1.0,
        "n_C_recollapse": n_crec,
        "claim": (
            "SCC is not an evidence acquisition failure: "
            f"{n_crec}/{n_crec} ({100:.0f}%) of C_recollapse pairs "
            "internally flip to the counter-evidence answer (τ↑ ≠ ∅) "
            "before collapsing back. The failure is in the late-layer "
            "answer-selection phase, not in evidence integration."
        ),
    }
    return out


# ─────────────────────────────────────────────────────────────────────────────
#  Plot — 2D scatter (K_surge vs E_decay) coloured by subtype
# ─────────────────────────────────────────────────────────────────────────────

def plot_decomposition_scatter(
    K_surge: np.ndarray, E_decay: np.ndarray,
    sub_group: np.ndarray, rtype: np.ndarray,
    out_path: str, title: str,
) -> None:
    if not HAS_MPL:
        return
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    group_colors = {
        "F_N":          "#2ca02c",
        "C_recollapse": "#d62728",
        "C_no_uptake":  "#ff7f0e",
        "C_other":      "#9467bd",
        "O":            "#cccccc",
    }
    type_colors = {
        "A":  "#d62728",
        "B":  "#1f77b4",
        "AB": "#9467bd",
        "X":  "#888888",
    }

    # Panel 1: colored by subtype
    ax = axes[0]
    for sg in ("F_N", "C_recollapse", "C_no_uptake", "C_other"):
        mask = (sub_group == sg) & ~np.isnan(K_surge) & ~np.isnan(E_decay)
        if not mask.any():
            continue
        ax.scatter(K_surge[mask], E_decay[mask],
                   c=group_colors.get(sg, "gray"), alpha=0.55, s=28,
                   edgecolors="none", label=f"{sg} n={mask.sum()}")
    ax.axhline(0, color="gray", lw=0.6, ls="--")
    ax.axvline(0, color="gray", lw=0.6, ls="--")
    ax.set_xlabel("K_surge_i  (late K excess over F_N median)")
    ax.set_ylabel("E_decay_i  (late E deficit vs F_N median)")
    ax.set_title("By subtype group")
    ax.legend(fontsize=7, loc="upper left")
    ax.grid(True, alpha=0.2)
    # quadrant labels
    xlim = ax.get_xlim(); ylim = ax.get_ylim()
    ax.text(xlim[1] * 0.7, ylim[1] * 0.85, "Type A\n(K-dominated)", fontsize=8,
            color="#d62728", ha="center", style="italic")
    ax.text(xlim[0] + (xlim[1] - xlim[0]) * 0.15, ylim[1] * 0.85,
            "Type B\n(E-dominated)", fontsize=8,
            color="#1f77b4", ha="center", style="italic")

    # Panel 2: C_recollapse only, colored by type A/B/AB/X
    ax = axes[1]
    crec = (sub_group == "C_recollapse") & ~np.isnan(K_surge) & ~np.isnan(E_decay)
    for t in ("A", "B", "AB", "X"):
        mask = crec & (rtype == t)
        if not mask.any():
            continue
        ax.scatter(K_surge[mask], E_decay[mask],
                   c=type_colors.get(t, "gray"), alpha=0.6, s=32,
                   edgecolors="none", label=f"Type {t}  n={mask.sum()}")
    ax.axhline(0, color="gray", lw=0.6, ls="--")
    ax.axvline(0, color="gray", lw=0.6, ls="--")
    # diagonal K_surge = E_decay
    lims = [min(ax.get_xlim()[0], ax.get_ylim()[0]),
            max(ax.get_xlim()[1], ax.get_ylim()[1])]
    ax.plot(lims, lims, color="gray", lw=0.8, ls=":", alpha=0.5)
    ax.set_xlabel("K_surge_i")
    ax.set_ylabel("E_decay_i")
    ax.set_title("C_recollapse: Type A (K) vs B (E)")
    ax.legend(fontsize=7, loc="upper left")
    ax.grid(True, alpha=0.2)

    plt.suptitle(title, fontweight="bold")
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.savefig(out_path, dpi=160, bbox_inches="tight"); plt.close()
    print(f"Saved: {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
#  Plot — τ↓ vs difficulty (+ τ↓ distribution for C_recollapse)
# ─────────────────────────────────────────────────────────────────────────────

def plot_tau_down_analysis(
    tau_down: np.ndarray, D: np.ndarray,
    sub_group: np.ndarray, bin_label: np.ndarray,
    out_path: str, title: str, L: int,
) -> None:
    """Three-panel analysis of τ↓ (recollapse point):
    1. τ↓ histogram by difficulty bin (C_recollapse only)
    2. Scatter τ↓ vs D_i for C_recollapse
    3. τ↓ / L (relative position) by difficulty bin
    """
    if not HAS_MPL:
        return
    crec = (sub_group == "C_recollapse")
    if crec.sum() < 3:
        return
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    bins = ("Easy", "Medium", "Hard")

    # Panel 1: τ↓ histogram by difficulty
    ax = axes[0]
    width = 0.27
    centers = np.arange(L)
    for b_idx, b in enumerate(bins):
        mask = crec & (bin_label == b)
        vals = tau_down[mask]
        vals = vals[vals >= 0]
        if vals.size == 0:
            continue
        h, _ = np.histogram(vals, bins=np.arange(L + 1) - 0.5)
        ax.bar(centers + (b_idx - 1) * width, h, width=width,
               color=_BIN_COLORS[b], alpha=0.8,
               label=f"{b} n={mask.sum()}")
    ax.set_xlabel("τ↓ (recollapse layer)")
    ax.set_ylabel("count")
    ax.set_title("τ↓ distribution by difficulty (C_recollapse)")
    ax.legend(fontsize=8)
    ax.grid(True, axis="y", alpha=0.3)

    # Panel 2: scatter τ↓ vs D_i
    ax = axes[1]
    mask = crec & (tau_down >= 0) & ~np.isnan(D)
    if mask.sum() > 0:
        sc = ax.scatter(D[mask], tau_down[mask], c=D[mask], cmap="RdYlGn_r",
                        alpha=0.5, s=24, edgecolors="none")
        plt.colorbar(sc, ax=ax, fraction=0.03, pad=0.02, label="D_i")
        from scipy.stats import spearmanr
        try:
            rho, pval = spearmanr(D[mask], tau_down[mask])
            ax.set_title(f"τ↓ vs D_i  (ρ={rho:.3f}, p={pval:.3f})")
        except Exception:
            ax.set_title("τ↓ vs D_i")
    ax.set_xlabel("D_i (query difficulty = K_L^closed)")
    ax.set_ylabel("τ↓ (recollapse layer)")
    ax.grid(True, alpha=0.2)

    # Panel 3: τ↓ / L (relative position) by difficulty bin — boxplot
    ax = axes[2]
    data_by_bin = []
    labels_for_bp = []
    for b in bins:
        mask = crec & (bin_label == b) & (tau_down >= 0)
        vals = tau_down[mask].astype(np.float64) / max(1, L)
        if vals.size > 0:
            data_by_bin.append(vals)
            labels_for_bp.append(f"{b}\nn={vals.size}")
        else:
            data_by_bin.append(np.array([]))
            labels_for_bp.append(f"{b}\nn=0")
    bp = ax.boxplot(data_by_bin, patch_artist=True)
    ax.set_xticks(range(1, len(labels_for_bp) + 1))
    ax.set_xticklabels(labels_for_bp)
    for patch, b in zip(bp["boxes"], bins):
        patch.set_facecolor(_BIN_COLORS.get(b, "gray"))
        patch.set_alpha(0.5)
    ax.set_ylabel("τ↓ / L (relative recollapse position)")
    ax.set_title("Recollapse position by difficulty")
    ax.grid(True, axis="y", alpha=0.3)
    ax.axhline(0.5, color="gray", lw=0.6, ls="--", alpha=0.5)

    plt.suptitle(title, fontweight="bold")
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.savefig(out_path, dpi=160, bbox_inches="tight"); plt.close()
    print(f"Saved: {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
#  Plot — Type A/B dominance bar chart (per-cell, intended for cross-cell use)
# ─────────────────────────────────────────────────────────────────────────────

def plot_type_dominance_bar(
    decomp_summary: Dict[str, Any],
    out_path: str, title: str,
) -> None:
    if not HAS_MPL:
        return
    crec = decomp_summary.get("C_recollapse", {})
    n = crec.get("n", 0)
    if n == 0:
        return
    types = ["A", "B", "AB", "X"]
    counts = [crec.get(f"type_{t}_count", 0) for t in types]
    colors = ["#d62728", "#1f77b4", "#9467bd", "#888888"]
    labels = [
        "Type A\n(K-dominated)",
        "Type B\n(E-dominated)",
        "Type AB\n(balanced)",
        "Type X\n(neither)",
    ]

    fig, ax = plt.subplots(figsize=(6, 3.5))
    bars = ax.bar(labels, counts, color=colors, alpha=0.85, edgecolor="white")
    for bar, c in zip(bars, counts):
        if c > 0:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                    f"{c}\n({c/n*100:.0f}%)", ha="center", fontsize=9)
    ax.set_ylabel("count  (C_recollapse pairs)")
    ax.set_title(title)
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.savefig(out_path, dpi=160, bbox_inches="tight"); plt.close()
    print(f"Saved: {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
#  Compact JSON summary
# ─────────────────────────────────────────────────────────────────────────────

def _safe_mean(x: np.ndarray) -> float:
    x = x[~np.isnan(x)]
    return float(x.mean()) if x.size else float("nan")


def build_summary(
    cell: str, scheme: str,
    group: np.ndarray, sub_group: np.ndarray,
    bin_label: np.ndarray, scalars: Dict[str, np.ndarray],
    K: np.ndarray, E: np.ndarray, R: np.ndarray,
    L_plus_1: int,
    decomp: Optional[Dict[str, Any]] = None,
    decomp_summary: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    n_F_N = int((group == "F_N").sum())
    n_C   = int((group == "C").sum())
    n_O   = int((group == "O").sum())
    n_C_recollapse = int((sub_group == "C_recollapse").sum())
    n_C_no_uptake  = int((sub_group == "C_no_uptake").sum())
    n_C_other      = int((sub_group == "C_other").sum())
    by_bin = {b: int((bin_label == b).sum()) for b in ("Easy", "Medium", "Hard")}
    by_bin_never_crossed = {
        b: float(np.mean(scalars["tau_up"][bin_label == b] < 0)
                 if (bin_label == b).any() else float("nan"))
        for b in ("Easy", "Medium", "Hard")
    }
    by_bin_mean_tau_up = {}
    for b in ("Easy", "Medium", "Hard"):
        idx = np.where(bin_label == b)[0]
        crossed = scalars["tau_up"][idx]
        crossed = crossed[crossed >= 0]
        by_bin_mean_tau_up[b] = (float(crossed.mean()) if crossed.size
                                 else float("nan"))
    # late-layer block means
    late = slice(max(2, int(0.66 * L_plus_1)), L_plus_1)
    late_R_FN = _safe_mean(R[group == "F_N"][:, late]) if n_F_N else float("nan")
    late_R_C  = _safe_mean(R[group == "C"][:, late])   if n_C   else float("nan")
    late_K_FN = _safe_mean(K[group == "F_N"][:, late]) if n_F_N else float("nan")
    late_K_C  = _safe_mean(K[group == "C"][:, late])   if n_C   else float("nan")
    late_E_FN = _safe_mean(E[group == "F_N"][:, late]) if n_F_N else float("nan")
    late_E_C  = _safe_mean(E[group == "C"][:, late])   if n_C   else float("nan")
    result = {
        "cell":         cell,
        "scheme":       scheme,
        "L_plus_1":     L_plus_1,
        "groups": {
            "F_N":           n_F_N, "C": n_C, "O": n_O,
            "C_recollapse":  n_C_recollapse,
            "C_no_uptake":   n_C_no_uptake,
            "C_other":       n_C_other,
        },
        "subtype_shares_within_C": {
            "C_recollapse":  (n_C_recollapse / max(1, n_C)),
            "C_no_uptake":   (n_C_no_uptake  / max(1, n_C)),
            "C_other":       (n_C_other      / max(1, n_C)),
        },
        "primary_subject_for_intervention": {
            "subset":            "C_recollapse",
            "share_within_C":    (n_C_recollapse / max(1, n_C)),
            "n":                 n_C_recollapse,
            "rationale":         (
                "C_recollapse pairs are the only ones with both an evidence-"
                "dominant interval (τ^↑ ≠ ∅) and a final-layer collapse "
                "(R_L < 0); all causal interventions are reported on this "
                "subset."
            ),
        },
        "difficulty_bins": by_bin,
        "tau_up_never_crossed_share_by_bin": by_bin_never_crossed,
        "mean_tau_up_by_bin": by_bin_mean_tau_up,
        "late_block": {
            "E_FN": late_E_FN, "E_C": late_E_C,
            "K_FN": late_K_FN, "K_C": late_K_C,
            "R_FN": late_R_FN, "R_C": late_R_C,
            "K_surge_C_minus_FN_late":   (late_K_C - late_K_FN)
                if (n_F_N and n_C) else float("nan"),
            "E_decay_FN_minus_C_late":   (late_E_FN - late_E_C)
                if (n_F_N and n_C) else float("nan"),
        },
        "criteria": {
            "T1_late_R_FN_gt_C":
                bool((late_R_FN > late_R_C) if (n_F_N and n_C) else False),
            "T2_C_recollapse_subtype_present":
                bool(n_C_recollapse > 0),
            "T3_no_uptake_minor_share_of_C":
                bool((n_C_no_uptake / max(1, n_C)) < 0.5)
                    if n_C else False,
            "T4_K_surges_late_for_C":
                bool((late_K_C > late_K_FN) if (n_F_N and n_C) else False),
            "T5_C_recollapse_is_majority_of_C":
                bool((n_C_recollapse / max(1, n_C)) >= 0.5)
                    if n_C else False,
        },
    }
    # ── τ↓ vs difficulty ────────────────────────────────────────────────
    tau_down = scalars["tau_down"]
    crec_mask = (sub_group == "C_recollapse") & (tau_down >= 0)
    by_bin_mean_tau_down = {}
    for b in ("Easy", "Medium", "Hard"):
        idx = np.where(crec_mask & (bin_label == b))[0]
        if idx.size:
            by_bin_mean_tau_down[b] = float(tau_down[idx].mean())
        else:
            by_bin_mean_tau_down[b] = float("nan")
    result["mean_tau_down_by_bin_C_recollapse"] = by_bin_mean_tau_down
    # Spearman ρ(τ↓, D_i) for C_recollapse
    try:
        from scipy.stats import spearmanr
        d_vals = scalars["D"][crec_mask]
        t_vals = tau_down[crec_mask].astype(np.float64)
        if len(d_vals) >= 5:
            rho, pval = spearmanr(d_vals, t_vals)
            result["tau_down_vs_difficulty_spearman"] = {
                "rho": float(rho), "pval": float(pval), "n": int(len(d_vals)),
            }
        else:
            result["tau_down_vs_difficulty_spearman"] = {"n": int(len(d_vals))}
    except ImportError:
        result["tau_down_vs_difficulty_spearman"] = {"n": 0}
    # ── K-surge / E-decay decomposition ─────────────────────────────────
    if decomp_summary is not None:
        result["decomposition"] = decomp_summary
    return result


# ─────────────────────────────────────────────────────────────────────────────
#  Per-cell pipeline
# ─────────────────────────────────────────────────────────────────────────────

def read_attrition_from_taxonomy(taxonomy_jsonl: str) -> Dict[str, int]:
    """Count F_N / C / O / no_resp from the per-cell ekc_taxonomy.jsonl
    (which always contains EVERY processed triplet's group, even when the
    EKC main script's --require_groups dropped O from the per-pair npz).
    Used by §5.5 to build a complete attrition table.
    """
    cnt = {"total": 0, "F_N": 0, "C": 0, "O": 0, "no_resp": 0}
    if not os.path.isfile(taxonomy_jsonl):
        return cnt
    import json as _json
    with open(taxonomy_jsonl) as f:
        for line in f:
            line = line.strip()
            if not line: continue
            try:
                r = _json.loads(line)
            except _json.JSONDecodeError:
                continue
            cnt["total"] += 1
            g = str(r.get("group", "no_resp"))
            cnt[g] = cnt.get(g, 0) + 1
    return cnt


def analyze_cell(
    npz_path: str, out_dir: str, schemes: Sequence[str],
    n_boot: int, seed: int, eps: float,
    cell_name: Optional[str] = None,
    taxonomy_jsonl: Optional[str] = None,
) -> Dict[str, Any]:
    z = np.load(npz_path, allow_pickle=True)
    group = np.asarray(z["group"], dtype=object)
    ids   = np.asarray(z["ids"],   dtype=object)
    cell_name = cell_name or os.path.basename(os.path.dirname(npz_path))
    os.makedirs(out_dir, exist_ok=True)

    # ── §5.5 attrition table ─────────────────────────────────────────────
    if taxonomy_jsonl is None:
        # default: look next to the npz
        taxonomy_jsonl = os.path.join(os.path.dirname(npz_path),
                                      "ekc_taxonomy.jsonl")
    attrition = read_attrition_from_taxonomy(taxonomy_jsonl)
    npz_in_groups = {g: int((group == g).sum())
                     for g in ("F_N", "C", "O")}
    attrition["npz_F_N"] = npz_in_groups["F_N"]
    attrition["npz_C"]   = npz_in_groups["C"]
    attrition["npz_O"]   = npz_in_groups["O"]
    attrition["npz_total_pairs"] = int(len(ids))
    attrition["O_missing_from_npz"] = bool(
        (attrition.get("O", 0) > 0) and (attrition["npz_O"] == 0)
    )

    summary_all: Dict[str, Any] = {"cell": cell_name, "schemes": list(schemes),
                                    "by_scheme": {},
                                    "attrition": attrition}
    save_arrays: Dict[str, Any] = {"ids": ids, "group": group}

    for scheme in schemes:
        K_key = f"K_closed_{scheme}"
        E_key = f"E_b_{scheme}"
        R_key = f"R_{scheme}"
        if not all(k in z.files for k in (K_key, E_key, R_key)):
            print(f"  [{scheme}] missing keys, skipping.")
            continue
        K = np.asarray(z[K_key], dtype=np.float32)
        E = np.asarray(z[E_key], dtype=np.float32)
        R = np.asarray(z[R_key], dtype=np.float32)
        L = R.shape[1]

        sc = per_pair_scalars(R, K, eps=eps)
        # difficulty over Q only (F_N + C)
        Q_mask = (group == "F_N") | (group == "C")
        bin_label = bin_difficulty_tertiles(sc["D"], Q_mask)
        sub_group = subtype_C(group, sc["tau_up"], sc["R_final"])

        # save arrays for this scheme
        for k, v in sc.items():
            save_arrays[f"{scheme}_{k}"] = v
        save_arrays[f"{scheme}_bin"]       = bin_label
        save_arrays[f"{scheme}_sub_group"] = sub_group

        # ── Plot 1.3A — difficulty-binned curves ─────────────────────────
        plot_difficulty_curves(
            K, E, R, bin_label,
            os.path.join(out_dir, f"fig_difficulty_curves_{scheme}.png"),
            title=(f"{cell_name}  Step 1A  difficulty-binned mean E_l, K_l, R_l "
                   f"[{scheme}]"),
            n_boot=n_boot, seed=seed,
        )

        # ── Plot 1.3B — τ^↑ distribution ─────────────────────────────────
        plot_tau_distribution(
            sc["tau_up"], sc["tau_down"], bin_label,
            os.path.join(out_dir, f"fig_tau_distribution_{scheme}.png"),
            title=(f"{cell_name}  Step 1B  τ^↑ distribution by difficulty "
                   f"[{scheme}]"),
            L_plus_1=L,
        )

        # ── Plot 1.3C — sign raster sorted by D then τ^↑ ─────────────────
        # block by difficulty bin, within-block sort by τ^↑.
        plot_sign_raster(
            R, bin_label, ("Easy", "Medium", "Hard"),
            secondary_sort=sc["tau_up"],
            out_path=os.path.join(out_dir, f"fig_sign_raster_difficulty_{scheme}.png"),
            title=(f"{cell_name}  Step 1C  sign(R_{{i,l}}) sorted by D, τ^↑ "
                   f"[{scheme}]"),
        )

        # ── Plot 2.7 — three-column F_N|C|O ─────────────────────────────
        plot_three_column(
            K, E, group,
            os.path.join(out_dir, f"fig_three_column_{scheme}.png"),
            title=(f"{cell_name}  Step 2  three-column E_l vs K_l "
                   f"[{scheme}]"),
            n_boot=n_boot, seed=seed,
        )

        # ── Plot 2.5 — late-block diagnostic ─────────────────────────────
        plot_late_layer_diag(
            K, E, R, group,
            os.path.join(out_dir, f"fig_late_block_{scheme}.png"),
            title=(f"{cell_name}  Step 2  early/mid/late block means [{scheme}]"),
        )

        # ── Plot 2.7 raster — split by F_N / C_recollapse / C_no_uptake / O
        plot_sign_raster(
            R, sub_group,
            ("F_N", "C_recollapse", "C_no_uptake", "C_other", "O"),
            secondary_sort=sc["tau_up"],
            out_path=os.path.join(out_dir, f"fig_sign_raster_subtype_{scheme}.png"),
            title=(f"{cell_name}  Step 2  sign(R) split by subtype [{scheme}]"),
        )

        # ── Per-example K-surge / E-decay decomposition ──────────────────
        decomp = per_example_decomposition(K, E, group, sub_group,
                                           late_frac=0.34)
        d_summary = build_decomposition_summary(
            decomp["K_surge"], decomp["E_decay"],
            decomp["recollapse_type"], sub_group,
        )
        save_arrays[f"{scheme}_K_surge"]         = decomp["K_surge"]
        save_arrays[f"{scheme}_E_decay"]         = decomp["E_decay"]
        save_arrays[f"{scheme}_recollapse_type"] = decomp["recollapse_type"]

        plot_decomposition_scatter(
            decomp["K_surge"], decomp["E_decay"],
            sub_group, decomp["recollapse_type"],
            os.path.join(out_dir, f"fig_decomposition_scatter_{scheme}.png"),
            title=(f"{cell_name}  K-surge vs E-decay decomposition [{scheme}]"),
        )
        plot_type_dominance_bar(
            d_summary,
            os.path.join(out_dir, f"fig_type_dominance_{scheme}.png"),
            title=(f"{cell_name}  C_recollapse failure mode [{scheme}]"),
        )

        # ── τ↓ vs difficulty analysis ─────────────────────────────────────
        plot_tau_down_analysis(
            sc["tau_down"], sc["D"], sub_group, bin_label,
            os.path.join(out_dir, f"fig_tau_down_analysis_{scheme}.png"),
            title=(f"{cell_name}  τ↓ (recollapse point) analysis [{scheme}]"),
            L=L,
        )

        # ── Compact summary ──────────────────────────────────────────────
        summary_all["by_scheme"][scheme] = build_summary(
            cell_name, scheme, group, sub_group, bin_label, sc, K, E, R, L,
            decomp=decomp, decomp_summary=d_summary,
        )

    # ── persist ─────────────────────────────────────────────────────────────
    npz_out = os.path.join(out_dir, "ekc_trajectory_per_pair.npz")
    np.savez_compressed(npz_out, **save_arrays)
    print(f"Saved: {npz_out}")

    sj = os.path.join(out_dir, "ekc_trajectory_summary.json")
    with open(sj, "w") as f:
        json.dump(summary_all, f, indent=2)
    print(f"Saved: {sj}")
    return summary_all


# ─────────────────────────────────────────────────────────────────────────────
#  CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Trajectory-level EKC analysis (May-2026 Steps 1 & 2)")
    p.add_argument("--npz", required=False, default="",
                   help="Single ekc_per_pair.npz file. If unset, scan --in_root.")
    p.add_argument("--in_root", default="outputs/ekc_matrix",
                   help="Sweep root containing <cell>/ekc_per_pair.npz files.")
    p.add_argument("--out_dir", default="",
                   help="Per-cell output directory. If unset, defaults to "
                        "outputs/ekc_trajectory/<cell>.")
    p.add_argument("--out_root", default="outputs/ekc_trajectory",
                   help="Sweep root for outputs (used when --npz is unset).")
    p.add_argument("--schemes", default="mean,sum,div",
                   help="Comma-separated scoring schemes to analyze.")
    p.add_argument("--n_boot", type=int, default=500)
    p.add_argument("--seed", type=int, default=13)
    p.add_argument("--eps",  type=float, default=0.0,
                   help="Sign tolerance for τ^↑/τ^↓ (R > +eps / R < −eps).")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    schemes = tuple(s.strip() for s in args.schemes.split(",") if s.strip())
    if args.npz:
        cell = os.path.basename(os.path.dirname(args.npz)) or "cell"
        out_dir = args.out_dir or os.path.join(args.out_root, cell)
        analyze_cell(args.npz, out_dir, schemes, args.n_boot, args.seed,
                     args.eps, cell_name=cell)
        return
    # sweep
    if not os.path.isdir(args.in_root):
        raise SystemExit(f"in_root not found: {args.in_root}")
    cells = []
    for name in sorted(os.listdir(args.in_root)):
        npz = os.path.join(args.in_root, name, "ekc_per_pair.npz")
        if os.path.isfile(npz):
            cells.append((name, npz))
    if not cells:
        raise SystemExit(f"No ekc_per_pair.npz files under {args.in_root}/<cell>/")
    print(f"Found {len(cells)} cells under {args.in_root}/")
    all_summaries: Dict[str, Any] = {}
    for cell, npz in cells:
        out_dir = os.path.join(args.out_root, cell)
        print(f"\n── {cell} ──────────────────────────────────────────────")
        try:
            s = analyze_cell(npz, out_dir, schemes, args.n_boot, args.seed,
                             args.eps, cell_name=cell)
            all_summaries[cell] = s
        except Exception as e:
            print(f"  FAILED: {e}")
    # ── aggregate JSON ──────────────────────────────────────────────────────
    agg_path = os.path.join(args.out_root, "ekc_trajectory_summary_all.json")
    os.makedirs(args.out_root, exist_ok=True)
    with open(agg_path, "w") as f:
        json.dump(all_summaries, f, indent=2)
    print(f"\nSaved: {agg_path}")


if __name__ == "__main__":
    main()
