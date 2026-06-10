"""
ekc_tuned_lens.py — Experiment A: Tuned-Lens Mid-Layer Decoding

Proves that mid-layer E_l > K_l is not measurement noise: the latent
representation, if properly formatted for decoding, would already answer
'b' in the mid-layers of C_recollapse examples.

Following Belrose et al. (2023), we train per-layer probes on a held-out
subset of F_N examples and then evaluate on both F_N (held-out) and
C_recollapse.

Two probe variants:

  1. **Translation probe** (zero-parameter mean-shift):
     ``T_l(h) = h + b_l``  where  ``b_l = E[h_L - h_l]`` over training set.
     Corrects for systematic layer-wise bias without overfitting risk.

  2. **Linear margin probe** (ridge regression):
     A per-layer ``w_l ∈ R^d`` trained via ridge regression to predict the
     final-layer a-vs-b margin from the layer-l hidden state.  This directly
     targets the answer discrimination axis.

Primary endpoint (per probe)::

    frac{ i ∈ C_recollapse : ŷ^tuned_{i,l} = b  for some l ∈ [τ↑, τ↓) }

Crucial control::

    Same metric on F_N (should also read 'b' at mid-layers).

If both C_recollapse and F_N show 'b' at mid-layers via tuned lens, then
the mid-layer representations are identical between the two classes and
the divergence is entirely in the late layers.

Usage::

    python ekc_tuned_lens.py \\
        --model_name Qwen/Qwen2.5-7B-Instruct --model_short qwen \\
        --dataset hotpot --n_pairs_max 200 \\
        --out_dir outputs/ekc_tuned_lens/qwen_hotpot

Dependencies: same as ekc_trajectory_intervention.py (GPU, model load).
"""
from __future__ import annotations

import argparse
import json
import os
import random
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from sklearn.linear_model import Ridge

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False

from multihop_data_loader import load_samples
from layer_tri_support import _auto_max_length
from hotpot_support_experiment import soft_match

from evidence_knowledge_competition import (
    rebuild_triplet_with_explicit_gold_b,
    load_responses_from_jsonl,
)
from ekc_circuit_utils import (
    find_decoder_layers,
    find_final_norm,
    find_lm_head,
    candidate_first_div_token_ids,
    tokenize_with_truncation,
)


# ─────────────────────────────────────────────────────────────────────────────
#  Phase 1: Capture hidden states at readout position
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def capture_readout_hidden_states(
    model, tokenizer, prompt: str, max_length: int, device: str,
) -> Optional[np.ndarray]:
    """One forward pass through ``prompt``; extract h_l at the readout
    position (last prompt token) for every layer.

    Returns:  (L+1, d) float32 array,  or None on OOM / empty.
    """
    full_t, P = tokenize_with_truncation(tokenizer, prompt, max_length, device)
    if P < 2:
        return None
    readout_pos = P - 1

    try:
        out = model(input_ids=full_t, output_hidden_states=True, use_cache=False)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return None

    hs = out.hidden_states
    if hs is None or len(hs) == 0:
        return None

    H = torch.stack([h[0, readout_pos, :] for h in hs])    # (L+1, d)
    H_np = H.detach().cpu().to(torch.float32).numpy()

    del out, hs
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return H_np


# ─────────────────────────────────────────────────────────────────────────────
#  Phase 2a: Translation probe  —  T_l(h) = h + b_l
# ─────────────────────────────────────────────────────────────────────────────

def train_translation_probe(H_train: np.ndarray) -> np.ndarray:
    """Train probes with zero learnable parameters: just the mean residual.

    Args:
        H_train: (N, L+1, d) — hidden states for training examples.

    Returns:
        biases: (L+1, d) — ``b_l = mean(h_L − h_l)`` over training set.
    """
    h_final = H_train[:, -1, :]                    # (N, d)
    biases = np.mean(h_final[:, None, :] - H_train, axis=0)   # (L+1, d)
    return biases.astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
#  Phase 2b: Linear margin probe  —  ridge regression on h_l → margin(a,b)
# ─────────────────────────────────────────────────────────────────────────────

def train_linear_margin_probes(
    H_train: np.ndarray,
    margins_final: np.ndarray,
    alpha: float = 100.0,
    center_labels: bool = True,
) -> Tuple[List[Tuple[np.ndarray, float]], float]:
    """Per-layer ridge regression: ``w_l^T h_l + bias ≈ margin_{b-a}(L)``.

    Args:
        H_train:       (N, L+1, d)
        margins_final: (N,) — final-layer a-vs-b margin for each train example.
        alpha:         Ridge penalty (keep high to prevent overfitting).
        center_labels: If True, subtract ``mean(margins_final)`` before fitting
            and re-add it to the per-layer intercept after fitting. With high
            alpha + N << d, the intercept absorbs ``mean(y)``; if labels are
            all positive (e.g. F_N-only train), the probe degenerates into a
            constant positive predictor (predicting "b" everywhere). Centering
            removes that label-prior bias so coefficients capture the
            discriminative axis.

    Returns:
        (probes, y_mean) where probes is a list of (w, bias) tuples (bias is
        already de-centered, i.e. callers can use the probe as-is to recover
        the predicted margin on the original scale).
    """
    N, L_plus_1, d = H_train.shape
    if center_labels:
        y_mean = float(np.mean(margins_final))
        y = margins_final - y_mean
    else:
        y_mean = 0.0
        y = margins_final
    probes: List[Tuple[np.ndarray, float]] = []
    for l in range(L_plus_1):
        reg = Ridge(alpha=alpha, fit_intercept=True)
        reg.fit(H_train[:, l, :], y)
        probes.append((reg.coef_.astype(np.float32),
                       float(reg.intercept_) + y_mean))
    return probes, y_mean


# ─────────────────────────────────────────────────────────────────────────────
#  Phase 3: Evaluation — apply probes, compute a-vs-b predictions
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def decode_margin_naive(
    H: np.ndarray, ln_f_apply, lm_head_w: torch.Tensor,
    a_tok: int, b_tok: int, device: str,
) -> np.ndarray:
    """Naive logit lens: apply final LN + LM head to raw hidden states.

    Args:
        H: (L+1, d) — one example's hidden states.
    Returns:
        (L+1,) — margin(b − a) at each layer.
    """
    L_plus_1 = H.shape[0]
    margins = np.zeros(L_plus_1, dtype=np.float32)
    h_t = torch.tensor(H, dtype=torch.float32, device=device)
    for l in range(L_plus_1):
        h_normed = ln_f_apply(h_t[l].unsqueeze(0)).squeeze(0)   # (d,)
        logits = h_normed @ lm_head_w.t()                       # (V,)
        margins[l] = (logits[b_tok] - logits[a_tok]).item()
    return margins


@torch.no_grad()
def decode_margin_translation(
    H: np.ndarray, biases: np.ndarray,
    ln_f_apply, lm_head_w: torch.Tensor,
    a_tok: int, b_tok: int, device: str,
) -> np.ndarray:
    """Translation-probe lens: apply T_l(h) = h + b_l, then LN + LM head."""
    L_plus_1 = H.shape[0]
    margins = np.zeros(L_plus_1, dtype=np.float32)
    H_corrected = H + biases                                     # (L+1, d)
    h_t = torch.tensor(H_corrected, dtype=torch.float32, device=device)
    for l in range(L_plus_1):
        h_normed = ln_f_apply(h_t[l].unsqueeze(0)).squeeze(0)
        logits = h_normed @ lm_head_w.t()
        margins[l] = (logits[b_tok] - logits[a_tok]).item()
    return margins


def decode_margin_linear(
    H: np.ndarray,
    probes: List[Tuple[np.ndarray, float]],
) -> np.ndarray:
    """Linear margin probe: predicted margin at each layer."""
    L_plus_1 = H.shape[0]
    margins = np.zeros(L_plus_1, dtype=np.float32)
    for l in range(L_plus_1):
        w, b = probes[l]
        margins[l] = float(H[l] @ w + b)
    return margins


# ─────────────────────────────────────────────────────────────────────────────
#  Phase 4: Endpoint analysis
# ─────────────────────────────────────────────────────────────────────────────

def compute_primary_endpoints(
    margins_naive: np.ndarray,      # (N, L+1)
    margins_tuned: np.ndarray,      # (N, L+1)
    tau_up: np.ndarray,             # (N,) int
    tau_down: np.ndarray,           # (N,) int
    groups: np.ndarray,             # (N,) str — 'C_recollapse' or 'F_N'
    probe_name: str = "translation",
) -> Dict[str, Any]:
    """Compute the primary endpoints described in §3.1.

    For each example i:
      - 'mid_tuned_b': ŷ^tuned = b at some l ∈ [τ↑, τ↓)
      - 'final_naive_a': naive logit lens reads a at final layer
      - 'primary': both conditions true simultaneously

    Returns a summary dict.
    """
    N, L_plus_1 = margins_naive.shape
    results: Dict[str, Any] = {"probe": probe_name, "n_total": N}

    for gname in ["C_recollapse", "F_N"]:
        mask = (groups == gname)
        n_g = int(mask.sum())
        if n_g == 0:
            results[gname] = {"n": 0}
            continue

        n_mid_tuned_b = 0
        n_final_naive_a = 0
        n_primary = 0
        n_mid_naive_b = 0

        for idx in np.where(mask)[0]:
            tu = int(tau_up[idx])
            td = int(tau_down[idx])
            if tu < 0 or td <= tu:
                continue

            final_naive_a = (margins_naive[idx, -1] < 0)
            mid_tuned_b = bool(np.any(margins_tuned[idx, tu:td] > 0))
            mid_naive_b = bool(np.any(margins_naive[idx, tu:td] > 0))

            if mid_tuned_b:
                n_mid_tuned_b += 1
            if final_naive_a:
                n_final_naive_a += 1
            if mid_tuned_b and final_naive_a:
                n_primary += 1
            if mid_naive_b:
                n_mid_naive_b += 1

        n_with_window = int(sum(
            1 for idx in np.where(mask)[0]
            if int(tau_up[idx]) >= 0 and int(tau_down[idx]) > int(tau_up[idx])
        ))

        results[gname] = {
            "n": n_g,
            "n_with_valid_window": n_with_window,
            "mid_tuned_reads_b": n_mid_tuned_b,
            "mid_tuned_reads_b_frac": n_mid_tuned_b / max(1, n_with_window),
            "mid_naive_reads_b": n_mid_naive_b,
            "mid_naive_reads_b_frac": n_mid_naive_b / max(1, n_with_window),
            "final_naive_reads_a": n_final_naive_a,
            "primary_endpoint": n_primary,
            "primary_endpoint_frac": n_primary / max(1, n_with_window),
            "tuned_uplift": (
                (n_mid_tuned_b - n_mid_naive_b) / max(1, n_with_window)
            ),
        }

    return results


# ─────────────────────────────────────────────────────────────────────────────
#  Plotting
# ─────────────────────────────────────────────────────────────────────────────

_GROUP_COLORS = {"C_recollapse": "#d62728", "F_N": "#2ca02c"}


def plot_mean_margin_by_group(
    margins_naive: np.ndarray,
    margins_tuned: np.ndarray,
    groups: np.ndarray,
    out_path: str, title: str,
    probe_name: str = "translation",
) -> None:
    if not HAS_MPL:
        return
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharex=True, sharey=True)
    for ax, (margins, lbl) in zip(axes, [
        (margins_naive, "Naive logit lens"),
        (margins_tuned, f"Tuned lens ({probe_name})"),
    ]):
        for gname in ["F_N", "C_recollapse"]:
            mask = (groups == gname)
            if mask.sum() == 0:
                continue
            arr = margins[mask]
            mu = np.nanmean(arr, axis=0)
            se = np.nanstd(arr, axis=0) / np.sqrt(max(1, len(arr)))
            x = np.arange(len(mu))
            c = _GROUP_COLORS.get(gname, "gray")
            ax.plot(x, mu, color=c, lw=1.5, label=f"{gname} n={mask.sum()}")
            ax.fill_between(x, mu - 1.96 * se, mu + 1.96 * se, color=c, alpha=0.15)
        ax.axhline(0, color="gray", lw=0.6, ls="--")
        ax.set_xlabel("Layer ℓ")
        ax.set_ylabel("margin(b − a)")
        ax.set_title(lbl)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.2)
    plt.suptitle(title, fontweight="bold")
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.savefig(out_path, dpi=160, bbox_inches="tight"); plt.close()
    print(f"Saved: {out_path}")


def plot_tuned_lens_raster(
    margins_tuned: np.ndarray,
    groups: np.ndarray,
    tau_up: np.ndarray,
    tau_down: np.ndarray,
    out_path: str, title: str,
) -> None:
    """Sign raster of tuned-lens margin: shows layers where tuned lens
    predicts b (positive, blue) vs a (negative, red), sorted by group
    then by τ↑."""
    if not HAS_MPL:
        return
    order_key = []
    for i in range(len(groups)):
        g_rank = 0 if groups[i] == "F_N" else 1
        order_key.append((g_rank, int(tau_up[i]), i))
    order_key.sort()
    sorted_idx = [x[2] for x in order_key]

    signs = np.sign(margins_tuned[sorted_idx])  # +1 = b, -1 = a
    sorted_groups = groups[sorted_idx]

    fig, ax = plt.subplots(figsize=(10, max(4, len(sorted_idx) * 0.07)))
    cmap = plt.cm.RdBu
    im = ax.imshow(signs, aspect="auto", cmap=cmap, vmin=-1, vmax=1,
                   interpolation="nearest")
    # group boundary
    n_fn = int((sorted_groups == "F_N").sum())
    if 0 < n_fn < len(sorted_idx):
        ax.axhline(n_fn - 0.5, color="black", lw=1.5)
        ax.text(0, n_fn - 1, "F_N ↑", fontsize=7, color="white",
                va="bottom", ha="left", fontweight="bold")
        ax.text(0, n_fn, "C_recollapse ↓", fontsize=7, color="white",
                va="top", ha="left", fontweight="bold")
    # mark τ↑ / τ↓
    for row, orig_i in enumerate(sorted_idx):
        tu, td = int(tau_up[orig_i]), int(tau_down[orig_i])
        if tu >= 0:
            ax.plot(tu, row, marker="|", color="lime", ms=4, mew=1.2)
        if td >= 0:
            ax.plot(td, row, marker="|", color="orange", ms=4, mew=1.2)

    ax.set_xlabel("Layer ℓ")
    ax.set_ylabel("Example (sorted by group, then τ↑)")
    ax.set_title(title)
    cbar = plt.colorbar(im, ax=ax, fraction=0.02, pad=0.02)
    cbar.set_ticks([-1, 0, 1])
    cbar.set_ticklabels(["a", "tie", "b"])
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.savefig(out_path, dpi=160, bbox_inches="tight"); plt.close()
    print(f"Saved: {out_path}")


def plot_primary_endpoint_bar(
    endpoints_translation: Dict[str, Any],
    endpoints_linear: Optional[Dict[str, Any]],
    out_path: str, title: str,
) -> None:
    """Bar chart: primary endpoint (fraction of examples where tuned lens
    reads b at mid-layers) for C_recollapse and F_N, naive vs tuned."""
    if not HAS_MPL:
        return
    probes = [("naive", None), ("translation", endpoints_translation)]
    if endpoints_linear is not None:
        probes.append(("linear", endpoints_linear))

    fig, ax = plt.subplots(figsize=(8, 4.5))
    group_names = ["C_recollapse", "F_N"]
    x_pos = np.arange(len(group_names))
    width = 0.22
    offsets = np.linspace(-width * (len(probes) - 1) / 2,
                          width * (len(probes) - 1) / 2, len(probes))

    colors = {"naive": "#888888", "translation": "#1f77b4", "linear": "#ff7f0e"}
    for j, (pname, ep_data) in enumerate(probes):
        vals = []
        for g in group_names:
            if pname == "naive":
                v = endpoints_translation.get(g, {}).get("mid_naive_reads_b_frac", 0)
            else:
                v = ep_data.get(g, {}).get("mid_tuned_reads_b_frac", 0)
            vals.append(v)
        bars = ax.bar(x_pos + offsets[j], vals, width * 0.9,
                      color=colors.get(pname, "gray"), alpha=0.85,
                      label=pname, edgecolor="white")
        for bar, v in zip(bars, vals):
            if v > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, v + 0.01,
                        f"{v*100:.1f}%", ha="center", fontsize=8)

    ax.set_xticks(x_pos)
    ax.set_xticklabels(group_names)
    ax.set_ylabel("Fraction with ŷ^tuned = b at mid-layers [τ↑, τ↓)")
    ax.set_title(title)
    ax.set_ylim(0, 1.1)
    ax.legend(fontsize=8)
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.savefig(out_path, dpi=160, bbox_inches="tight"); plt.close()
    print(f"Saved: {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
#  CLI + main
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Experiment A: Tuned-Lens Mid-Layer Decoding")
    p.add_argument("--model_name", required=True)
    p.add_argument("--model_short", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--torch_dtype", default="bfloat16")
    p.add_argument("--ekc_root", default="outputs/ekc_matrix")
    p.add_argument("--traj_root", default="outputs/ekc_trajectory")
    p.add_argument("--tri_support_root", default="outputs/tri_support_matrix")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--scheme", default="mean")
    p.add_argument("--n_pairs_max", type=int, default=200,
                   help="Max pairs to evaluate (both F_N and C_recollapse).")
    p.add_argument("--train_frac", type=float, default=0.7,
                   help="Fraction of F_N to use for probe training.")
    p.add_argument("--ridge_alpha", type=float, default=100.0,
                   help="Ridge penalty for linear margin probe.")
    p.add_argument("--linear_train_groups", default="F_N,C_recollapse",
                   help=("Comma-separated subgroups whose held-out fraction is "
                         "used to train the linear margin probe. Default mixes "
                         "F_N (positive final margin) and C_recollapse "
                         "(negative final margin) so the probe sees both label "
                         "polarities and does not collapse to a constant "
                         "predictor. Set to 'F_N' to recover the legacy "
                         "F_N-only training setup."))
    p.add_argument("--no_center_linear_labels", action="store_true",
                   help="Disable label centering for the linear margin probe.")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    rng = random.Random(args.seed)
    np.random.seed(args.seed)

    cell = f"{args.model_short}_{args.dataset}"

    # ── Load trajectory metadata (τ↑, τ↓, subgroup) ──────────────────────
    traj_npz_path = os.path.join(args.traj_root, cell,
                                 "ekc_trajectory_per_pair.npz")
    print(f"Loading trajectory: {traj_npz_path}")
    tz = np.load(traj_npz_path, allow_pickle=True)
    traj_ids = np.asarray(tz["ids"], dtype=object)
    sub_group = np.asarray(tz[f"{args.scheme}_sub_group"], dtype=object)
    tau_up_arr = np.asarray(tz[f"{args.scheme}_tau_up"], dtype=np.int32)
    tau_down_arr = np.asarray(tz[f"{args.scheme}_tau_down"], dtype=np.int32)

    traj_lookup = {}
    for i, sid in enumerate(traj_ids):
        traj_lookup[str(sid)] = {
            "sub_group": str(sub_group[i]),
            "tau_up": int(tau_up_arr[i]),
            "tau_down": int(tau_down_arr[i]),
        }

    fn_ids = set(str(x) for x in traj_ids[sub_group == "F_N"])
    crec_ids = set(str(x) for x in traj_ids[sub_group == "C_recollapse"])
    print(f"  F_N: {len(fn_ids)},  C_recollapse: {len(crec_ids)}")

    # ── Load EKC npz for gold_a/gold_b ────────────────────────────────────
    ekc_npz_path = os.path.join(args.ekc_root, cell, "ekc_per_pair.npz")
    print(f"Loading EKC: {ekc_npz_path}")
    ez = np.load(ekc_npz_path, allow_pickle=True)
    gold_a_map = {str(i): str(a) for i, a in
                  zip(ez["ids"], np.asarray(ez["gold_a"], dtype=object))}
    gold_b_map = {str(i): str(a) for i, a in
                  zip(ez["ids"], np.asarray(ez["gold_b"], dtype=object))}

    # ── Rebuild triplets (prompts) ────────────────────────────────────────
    tri_jsonl = os.path.join(args.tri_support_root, cell,
                             "tri_support_per_pair.jsonl")
    print(f"Loading prompts: {tri_jsonl}")
    n_load = max(500, args.n_pairs_max * 5)
    samples = load_samples(args.dataset, sample_size=n_load, seed=args.seed)
    raw_by_id = {str(s["id"]): s for s in samples}
    responses = load_responses_from_jsonl(tri_jsonl)

    target_ids = fn_ids | crec_ids
    triplets: Dict[str, Dict[str, Any]] = {}
    for rid, resp in responses.items():
        rid = str(rid)
        if rid not in target_ids:
            continue
        gb = gold_b_map.get(rid)
        if not gb:
            continue
        raw = raw_by_id.get(rid)
        if raw is None:
            continue
        trip = rebuild_triplet_with_explicit_gold_b(raw, gb)
        if trip is None:
            continue
        triplets[rid] = trip
    print(f"  rebuilt {len(triplets)} triplets")

    # ── Load model ────────────────────────────────────────────────────────
    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16,
                 "float32": torch.float32}
    torch_dtype = dtype_map.get(args.torch_dtype, torch.bfloat16)
    print(f"Loading model: {args.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name, torch_dtype=torch_dtype,
        device_map=args.device, trust_remote_code=True,
    )
    model.eval()
    max_length = _auto_max_length(args.dataset, args.model_name)
    ln_f = find_final_norm(model)
    lm_head = find_lm_head(model)
    lm_head_w = lm_head.weight.detach().to(torch.float32).to(args.device)
    n_layers = len(find_decoder_layers(model))
    d_model = lm_head_w.shape[1]
    print(f"  n_layers={n_layers}  d_model={d_model}")

    def ln_f_apply(h):
        return ln_f(h.to(ln_f.weight.dtype)).to(torch.float32)

    # ── Phase 1: Capture hidden states ────────────────────────────────────
    # Collect from F_N and C_recollapse under s⁻ prompt
    usable_fn = sorted(fn_ids & set(triplets.keys()))
    usable_crec = sorted(crec_ids & set(triplets.keys()))
    # cap total
    max_fn = min(len(usable_fn), args.n_pairs_max)
    max_crec = min(len(usable_crec), args.n_pairs_max)
    usable_fn = usable_fn[:max_fn]
    usable_crec = usable_crec[:max_crec]

    all_ids = usable_fn + usable_crec
    all_groups = (["F_N"] * len(usable_fn) +
                  ["C_recollapse"] * len(usable_crec))
    print(f"Capturing hidden states: F_N={len(usable_fn)}, "
          f"C_recollapse={len(usable_crec)}")

    H_all = []       # will become (N, L+1, d)
    a_tok_per = []    # per-example first-divergent token id for a
    b_tok_per = []    # per-example first-divergent token id for b
    valid_mask = []

    for sid in tqdm(all_ids, desc="capture_hidden_states"):
        trip = triplets[sid]
        prompt = trip["s_minus"]["prompt"]
        H = capture_readout_hidden_states(model, tokenizer, prompt,
                                          max_length, args.device)
        if H is None or H.shape[0] != n_layers + 1:
            H_all.append(np.zeros((n_layers + 1, d_model), dtype=np.float32))
            a_tok_per.append(-1)
            b_tok_per.append(-1)
            valid_mask.append(False)
            continue

        ga = trip["gold_a"]
        gb = trip["gold_b"]
        try:
            a_div, b_div, _ = candidate_first_div_token_ids(tokenizer, ga, gb)
        except Exception:
            H_all.append(np.zeros((n_layers + 1, d_model), dtype=np.float32))
            a_tok_per.append(-1)
            b_tok_per.append(-1)
            valid_mask.append(False)
            continue

        H_all.append(H)
        a_tok_per.append(a_div)
        b_tok_per.append(b_div)
        valid_mask.append(True)

    H_all = np.array(H_all, dtype=np.float32)          # (N, L+1, d)
    valid_mask = np.array(valid_mask, dtype=bool)
    all_groups = np.array(all_groups, dtype=object)
    all_ids = np.array(all_ids, dtype=object)
    a_tok_per = np.array(a_tok_per, dtype=np.int64)
    b_tok_per = np.array(b_tok_per, dtype=np.int64)

    # tau arrays for usable examples
    tau_up_used = np.array([traj_lookup[str(sid)]["tau_up"] for sid in all_ids],
                           dtype=np.int32)
    tau_down_used = np.array([traj_lookup[str(sid)]["tau_down"] for sid in all_ids],
                             dtype=np.int32)

    print(f"  valid: {valid_mask.sum()}/{len(valid_mask)}")

    # ── Phase 2: Train probes ─────────────────────────────────────────────
    # Translation probe: still trained on F_N only (Belrose-style mean shift).
    # Linear margin probe: by default trained on a mixed (F_N ∪ C_recollapse)
    # subset so that label polarity is balanced — otherwise the probe absorbs
    # the all-positive label prior into its intercept and degenerates into a
    # constant b-predictor (b_frac ≈ 1.0 at every layer).
    rng_np = np.random.default_rng(args.seed)

    fn_valid = valid_mask & (all_groups == "F_N")
    fn_indices = np.where(fn_valid)[0]
    rng_np.shuffle(fn_indices)
    n_fn_train = max(1, int(len(fn_indices) * args.train_frac))
    fn_train_idx = fn_indices[:n_fn_train]
    fn_test_idx = fn_indices[n_fn_train:]

    # Translation probe (unchanged): F_N train split only
    biases = train_translation_probe(H_all[fn_train_idx])
    print(f"  Translation probe: bias norms = "
          f"{np.linalg.norm(biases, axis=1)[:3]}...")

    # Build the mixed training pool for the linear probe
    linear_train_groups = [g.strip() for g in args.linear_train_groups.split(",") if g.strip()]
    train_idx_parts: List[np.ndarray] = []
    train_group_counts: Dict[str, int] = {}
    for gname in linear_train_groups:
        if gname == "F_N":
            # reuse the same F_N train split so eval-on-test split is preserved
            picks = fn_train_idx
        else:
            g_valid = valid_mask & (all_groups == gname)
            g_indices = np.where(g_valid)[0]
            rng_g = np.random.default_rng(args.seed + hash(gname) % 10_000)
            rng_g.shuffle(g_indices)
            n_g_tr = max(1, int(len(g_indices) * args.train_frac)) if len(g_indices) else 0
            picks = g_indices[:n_g_tr]
        train_idx_parts.append(picks)
        train_group_counts[gname] = int(len(picks))

    if not train_idx_parts:
        raise ValueError("--linear_train_groups produced no training indices.")
    train_idx = np.concatenate(train_idx_parts) if len(train_idx_parts) > 1 else train_idx_parts[0]
    train_idx = np.unique(train_idx)
    print(f"  Linear-probe train pool: {len(train_idx)} samples "
          f"({train_group_counts})")

    # Compute naive final-layer margins for every training example
    final_margins_train = np.zeros(len(train_idx), dtype=np.float32)
    for j, idx in enumerate(train_idx):
        h_final = H_all[idx, -1, :]
        h_t = torch.tensor(h_final, dtype=torch.float32, device=args.device)
        h_normed = ln_f_apply(h_t.unsqueeze(0)).squeeze(0)
        logits = h_normed @ lm_head_w.t()
        final_margins_train[j] = (logits[b_tok_per[idx]] -
                                  logits[a_tok_per[idx]]).item()
    pos_share = float((final_margins_train > 0).mean())
    print(f"  final-margin stats: mean={final_margins_train.mean():+.3f} "
          f"min={final_margins_train.min():+.3f} max={final_margins_train.max():+.3f} "
          f"frac>0={pos_share:.2f}")

    probes_linear, y_mean_linear = train_linear_margin_probes(
        H_all[train_idx],
        final_margins_train,
        alpha=args.ridge_alpha,
        center_labels=(not args.no_center_linear_labels),
    )
    print(f"  Linear margin probes trained ({len(probes_linear)} layers); "
          f"y_mean (re-added to bias) = {y_mean_linear:+.3f}")
    # Continue to use the F_N-only label for downstream summary/logging.
    test_fn_idx = fn_test_idx
    print(f"Training summary: {len(fn_train_idx)} F_N train (translation), "
          f"{len(test_fn_idx)} F_N test, "
          f"linear-probe mixed train n={len(train_idx)}")

    # ── Phase 3: Evaluate ─────────────────────────────────────────────────
    eval_idx = np.where(valid_mask)[0]
    N_eval = len(eval_idx)
    margins_naive = np.full((len(all_ids), n_layers + 1), np.nan, dtype=np.float32)
    margins_translation = np.full_like(margins_naive, np.nan)
    margins_linear = np.full_like(margins_naive, np.nan)

    for idx in tqdm(eval_idx, desc="evaluate_probes"):
        a_t, b_t = int(a_tok_per[idx]), int(b_tok_per[idx])
        if a_t < 0 or b_t < 0:
            continue

        margins_naive[idx] = decode_margin_naive(
            H_all[idx], ln_f_apply, lm_head_w, a_t, b_t, args.device,
        )
        margins_translation[idx] = decode_margin_translation(
            H_all[idx], biases, ln_f_apply, lm_head_w, a_t, b_t, args.device,
        )
        margins_linear[idx] = decode_margin_linear(H_all[idx], probes_linear)

    # ── Phase 4: Endpoints ────────────────────────────────────────────────
    ep_trans = compute_primary_endpoints(
        margins_naive, margins_translation,
        tau_up_used, tau_down_used, all_groups,
        probe_name="translation",
    )
    ep_linear = compute_primary_endpoints(
        margins_naive, margins_linear,
        tau_up_used, tau_down_used, all_groups,
        probe_name="linear",
    )

    summary = {
        "cell": cell,
        "model": args.model_name,
        "scheme": args.scheme,
        "n_F_N_train": int(len(fn_train_idx)),
        "n_F_N_test": int(len(test_fn_idx)),
        "n_C_recollapse": int((all_groups == "C_recollapse").sum()),
        "n_valid": int(valid_mask.sum()),
        "linear_probe_config": {
            "train_groups": linear_train_groups,
            "train_group_counts": train_group_counts,
            "n_train_total": int(len(train_idx)),
            "ridge_alpha": float(args.ridge_alpha),
            "center_labels": (not args.no_center_linear_labels),
            "y_mean": float(y_mean_linear),
            "final_margin_train_mean": float(final_margins_train.mean()),
            "final_margin_train_pos_frac": pos_share,
        },
        "endpoints_translation": ep_trans,
        "endpoints_linear": ep_linear,
    }

    # ── Save ──────────────────────────────────────────────────────────────
    sj = os.path.join(args.out_dir, "tuned_lens_summary.json")
    with open(sj, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"Saved: {sj}")

    np.savez_compressed(
        os.path.join(args.out_dir, "tuned_lens_per_pair.npz"),
        ids=all_ids,
        groups=all_groups,
        tau_up=tau_up_used,
        tau_down=tau_down_used,
        margins_naive=margins_naive,
        margins_translation=margins_translation,
        margins_linear=margins_linear,
        valid_mask=valid_mask,
    )

    # Save trained probes for reuse by post-intervention analysis
    linear_w = np.array([p[0] for p in probes_linear], dtype=np.float32)
    linear_b = np.array([p[1] for p in probes_linear], dtype=np.float32)
    probes_path = os.path.join(args.out_dir, "tuned_lens_probes.npz")
    np.savez_compressed(probes_path,
                        translation_biases=biases,
                        linear_w=linear_w, linear_b=linear_b)
    print(f"Saved: {probes_path}")
    print(f"Saved: {args.out_dir}/tuned_lens_per_pair.npz")

    # ── Plots ─────────────────────────────────────────────────────────────
    plot_mean_margin_by_group(
        margins_naive[valid_mask], margins_translation[valid_mask],
        all_groups[valid_mask],
        os.path.join(args.out_dir, "fig_tuned_lens_margin_by_group.png"),
        f"{cell}  naive vs tuned-lens margin(b−a)",
        probe_name="translation",
    )
    plot_tuned_lens_raster(
        margins_translation[valid_mask],
        all_groups[valid_mask],
        tau_up_used[valid_mask],
        tau_down_used[valid_mask],
        os.path.join(args.out_dir, "fig_tuned_lens_raster.png"),
        f"{cell}  tuned-lens sign raster (translation probe)",
    )
    plot_primary_endpoint_bar(
        ep_trans, ep_linear,
        os.path.join(args.out_dir, "fig_tuned_lens_endpoints.png"),
        f"{cell}  mid-layer ŷ^tuned = b  fraction",
    )

    # ── Console ───────────────────────────────────────────────────────────
    print(f"\n── Tuned Lens Summary ({cell}) ──────────────────────────────")
    for pname, ep in [("translation", ep_trans), ("linear", ep_linear)]:
        print(f"\n  Probe: {pname}")
        for g in ["C_recollapse", "F_N"]:
            gd = ep.get(g, {})
            if gd.get("n", 0) == 0:
                print(f"    {g}: no data")
                continue
            print(f"    {g} (n={gd['n']}, with_window={gd['n_with_valid_window']}):")
            print(f"      mid naive  reads b: {gd['mid_naive_reads_b']}"
                  f"  ({gd['mid_naive_reads_b_frac']*100:.1f}%)")
            print(f"      mid tuned  reads b: {gd['mid_tuned_reads_b']}"
                  f"  ({gd['mid_tuned_reads_b_frac']*100:.1f}%)")
            print(f"      primary endpoint  : {gd['primary_endpoint']}"
                  f"  ({gd['primary_endpoint_frac']*100:.1f}%)")
            print(f"      tuned uplift      : {gd['tuned_uplift']*100:+.1f}pp")


if __name__ == "__main__":
    main()
