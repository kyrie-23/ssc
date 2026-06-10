"""
ekc_bridging_dose.py — Two supplementary experiments for the intervention.

Experiment 1  **Bridging analysis**
    For each C_recollapse sample, compute the cosine similarity between the
    tuned-lens "b-pointing direction" (the gradient in residual space that
    the linear probe uses to read margin(b−a) at the evidence peak l*)
    and the intervention direction d_i = (u_b − u_a)/‖·‖.
    High cosine (>0.7) proves these are the same axis.

Experiment 2  **Dose-response**
    Sweep λ ∈ {0.5, 1.0, 1.5, 2.0} and for each, measure:
      - sign flip rate     (margin goes from <0 to >0)
      - forced binary      P(b)>P(a) rate
      - behavioral rescue  ŷ=b
      - s+ preservation    ŷ(s+)=a after intervention
    If forced binary plateaus at λ>1 but behavioral rescue does not catch up,
    this proves vocabulary decoding is an independent bottleneck.

Usage::

    python ekc_bridging_dose.py \\
      --model_name Qwen/Qwen2.5-7B-Instruct --model_short qwen --dataset hotpot \\
      --out_dir outputs/ekc_bridging_dose/qwen_hotpot \\
      --n_pairs_max 80 --lambdas 0.5,1.0,1.5,2.0
"""
from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False


# ─────────────────────────────────────────────────────────────────────────────
#  Experiment 1: Bridging — cos(tuned-lens w, d_i)
# ─────────────────────────────────────────────────────────────────────────────

def _capture_all_hidden_states(
    model, tokenizer, triplets: Dict[str, Any],
    device: str, max_length: int, desc: str = "capture h",
) -> Tuple[Dict[str, np.ndarray], int]:
    """Forward-pass each triplet's s_minus, return {id: (L+1, d)} arrays."""
    from tqdm import tqdm
    from ekc_circuit_utils import tokenize_with_truncation

    H_map: Dict[str, np.ndarray] = {}
    n_layers = -1
    for sid, trip in tqdm(triplets.items(), desc=desc, leave=False):
        prompt = trip["s_minus"]["prompt"]
        full_t, P = tokenize_with_truncation(tokenizer, prompt, max_length, device)
        if P < 2:
            continue
        readout_pos = P - 1
        try:
            out = model(input_ids=full_t, output_hidden_states=True, use_cache=False)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache(); continue
        hs = out.hidden_states
        H_i = torch.stack([h[0, readout_pos, :] for h in hs])
        H_map[sid] = H_i.detach().cpu().to(torch.float32).numpy()
        if n_layers < 0:
            n_layers = len(hs) - 1
        del out, hs
        torch.cuda.empty_cache()
    return H_map, n_layers


def _train_probes_from_fn(
    fn_triplets: Dict[str, Any], H_fn: Dict[str, np.ndarray],
    tokenizer, W_U_cpu: np.ndarray, n_layers_plus1: int,
    ridge_alpha: float = 100.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Train translation + linear probes from F_N hidden states.

    Returns (translation_biases, linear_w, linear_b).
    """
    from sklearn.linear_model import Ridge
    from ekc_circuit_utils import candidate_first_div_token_ids

    ids_ok = [sid for sid in fn_triplets if sid in H_fn]
    if len(ids_ok) < 5:
        return None, None, None

    d = H_fn[ids_ok[0]].shape[1]
    H_all = np.stack([H_fn[sid] for sid in ids_ok])  # (N, L+1, d)

    # translation biases: mean(h_L - h_l)
    h_final = H_all[:, -1, :]
    biases = np.mean(h_final[:, None, :] - H_all, axis=0).astype(np.float32)

    # final-layer margins for linear probe targets
    final_margins = []
    for sid in ids_ok:
        trip = fn_triplets[sid]
        ga, gb = trip["gold_a"], trip["gold_b"]
        a_div, b_div, _ = candidate_first_div_token_ids(tokenizer, ga, gb)
        if a_div < 0 or b_div < 0 or a_div == b_div:
            final_margins.append(0.0)
            continue
        h_L = H_fn[sid][-1]
        logits = h_L @ W_U_cpu.T
        final_margins.append(float(logits[b_div] - logits[a_div]))
    final_margins = np.array(final_margins, dtype=np.float32)

    # Center labels so the intercept does not absorb the all-positive
    # F_N label prior (otherwise w_l shrinks toward 0 under high alpha
    # and the probe collapses to a constant b-predictor).
    y_mean = float(np.mean(final_margins))
    y_centered = final_margins - y_mean

    linear_w = np.zeros((n_layers_plus1, d), dtype=np.float32)
    linear_b = np.zeros(n_layers_plus1, dtype=np.float32)
    for l in range(n_layers_plus1):
        reg = Ridge(alpha=ridge_alpha, fit_intercept=True)
        reg.fit(H_all[:, l, :], y_centered)
        linear_w[l] = reg.coef_.astype(np.float32)
        linear_b[l] = float(reg.intercept_) + y_mean

    return biases, linear_w, linear_b


@torch.no_grad()
def bridging_analysis(
    model, tokenizer, triplets: Dict[str, Any],
    fn_triplets: Dict[str, Any],
    probes_path: str, traj_lookup: Dict,
    device: str, max_length: int,
) -> Tuple[Dict[str, Any], List[Dict]]:
    """Bridging: compare tuned-lens reading direction with intervention d_i.

    Trains probes on-the-fly from F_N examples if probes_path is missing.

    Three complementary metrics:
      1. cos(w_l*, d_i)          — per-example cosine between the global linear
                                    probe weight and the per-example d_i.
      2. corr(probe_margin, d_i·h)— across-example Pearson correlation between
                                    probe-decoded margin and projection of h
                                    onto d_i.
      3. Translation probe path  — margin_trans = d_i^T · (h + bias).
    """
    from ekc_circuit_utils import (
        find_lm_head, find_final_norm, candidate_first_div_token_ids,
    )

    W_U = find_lm_head(model).weight.detach().to(torch.float32).to(device)
    ln_f = find_final_norm(model)

    def ln_f_apply(h):
        return ln_f(h.to(ln_f.weight.dtype)).to(torch.float32)

    # load or train probes
    if os.path.isfile(probes_path):
        print(f"  Loading pre-trained probes: {probes_path}")
        pz = np.load(probes_path)
        linear_w = pz["linear_w"]
        linear_b = pz["linear_b"]
        trans_bias = pz["translation_biases"]
    else:
        print(f"  Probes not found at {probes_path} — training from F_N ...")
        H_fn, n_layers = _capture_all_hidden_states(
            model, tokenizer, fn_triplets, device, max_length,
            desc="F_N hidden states")
        W_U_cpu = W_U.detach().cpu().numpy()
        trans_bias, linear_w, linear_b = _train_probes_from_fn(
            fn_triplets, H_fn, tokenizer, W_U_cpu, n_layers + 1)
        if trans_bias is None:
            print(f"  WARNING: too few F_N examples for probe training — skipping bridging")
            return {}, []
        probes_save = os.path.join(os.path.dirname(probes_path) or ".",
                                   "tuned_lens_probes.npz")
        os.makedirs(os.path.dirname(probes_save) or ".", exist_ok=True)
        np.savez_compressed(probes_save,
                            translation_biases=trans_bias,
                            linear_w=linear_w, linear_b=linear_b)
        print(f"  Saved retro-fitted probes: {probes_save}")
        del H_fn

    # capture C_recollapse hidden states
    H_crec, _ = _capture_all_hidden_states(
        model, tokenizer, triplets, device, max_length,
        desc="C_rec hidden states")

    cosines = []
    probe_margins = []
    di_projections = []
    trans_margins = []
    details = []

    for sid, trip in triplets.items():
        if sid not in H_crec:
            continue
        ga, gb = trip["gold_a"], trip["gold_b"]
        a_div, b_div, _ = candidate_first_div_token_ids(tokenizer, ga, gb)
        if a_div < 0 or b_div < 0 or a_div == b_div:
            continue

        d_i_raw = (W_U[b_div] - W_U[a_div]).to(torch.float32)
        d_norm = torch.linalg.norm(d_i_raw).clamp_min(1e-12)
        d_i = d_i_raw / d_norm

        meta = traj_lookup.get(sid, {})
        tau_up = meta.get("tau_up", -1)
        tau_down = meta.get("tau_down", -1)
        if tau_up < 0 or tau_down <= tau_up:
            continue

        R_vals = meta.get("R_per_layer", None)
        if R_vals is not None and len(R_vals) > 0:
            candidates = list(range(tau_up, min(tau_down, len(R_vals))))
            if candidates:
                l_star = int(candidates[np.argmax([R_vals[l] for l in candidates])])
            else:
                l_star = (tau_up + tau_down) // 2
        else:
            l_star = (tau_up + tau_down) // 2

        if l_star >= linear_w.shape[0]:
            continue

        h_l = torch.tensor(H_crec[sid][l_star], dtype=torch.float32, device=device)

        # metric 1: cos(w_l*, d_i)
        w_l = torch.tensor(linear_w[l_star], dtype=torch.float32, device=device)
        w_norm = torch.linalg.norm(w_l).clamp_min(1e-12)
        cos_val = float(torch.dot(w_l / w_norm, d_i).item())
        cosines.append(cos_val)

        # metric 2 components: probe margin vs d_i·h at l*
        probe_m = float((h_l @ w_l).item() + linear_b[l_star])
        di_proj = float(torch.dot(h_l, d_i).item())
        probe_margins.append(probe_m)
        di_projections.append(di_proj)

        # metric 3: translation probe margin at l*
        bias_l = torch.tensor(trans_bias[l_star], dtype=torch.float32, device=device)
        h_corr = h_l + bias_l
        h_normed = ln_f_apply(h_corr.unsqueeze(0)).squeeze(0)
        logits_corr = h_normed @ W_U.t()
        trans_m = float((logits_corr[b_div] - logits_corr[a_div]).item())
        trans_margins.append(trans_m)

        details.append({
            "id": sid, "l_star": l_star,
            "tau_up": tau_up, "tau_down": tau_down,
            "cos_w_d": cos_val,
            "probe_margin_l_star": probe_m,
            "di_projection_l_star": di_proj,
            "trans_margin_l_star": trans_m,
        })

    n = len(cosines)
    cosines_arr = np.array(cosines, dtype=np.float64)
    pm = np.array(probe_margins, dtype=np.float64)
    dp = np.array(di_projections, dtype=np.float64)
    tm = np.array(trans_margins, dtype=np.float64)

    corr_probe_di = float(np.corrcoef(pm, dp)[0, 1]) if n > 2 else float("nan")
    corr_trans_di = float(np.corrcoef(tm, dp)[0, 1]) if n > 2 else float("nan")

    # ── Random-direction baseline ──────────────────────────────────────
    rng = np.random.default_rng(42)
    d_dim = int(linear_w.shape[1])
    n_rand = 1000
    rand_abs_cosines: List[float] = []
    for det in details:
        sid = det["id"]
        trip = triplets[sid]
        ga, gb = trip["gold_a"], trip["gold_b"]
        a_div, b_div, _ = candidate_first_div_token_ids(tokenizer, ga, gb)
        d_i_raw = (W_U[b_div] - W_U[a_div]).to(torch.float32)
        d_i_np = (d_i_raw / torch.linalg.norm(d_i_raw).clamp_min(1e-12)).cpu().numpy()
        rvecs = rng.standard_normal((n_rand, d_dim)).astype(np.float32)
        rvecs /= np.linalg.norm(rvecs, axis=1, keepdims=True)
        rand_abs_cosines.extend(np.abs(rvecs @ d_i_np).tolist())

    rand_arr = np.array(rand_abs_cosines, dtype=np.float64)
    actual_abs = np.abs(cosines_arr)
    rand_mean = float(rand_arr.mean()) if len(rand_arr) else float("nan")
    rand_std = float(rand_arr.std()) if len(rand_arr) else float("nan")
    actual_abs_mean = float(actual_abs.mean()) if n else float("nan")
    # z-score of actual |cos(V,D)| against random distribution
    z_score = float((actual_abs_mean - rand_mean) / max(rand_std, 1e-12))

    summary = {
        "n_pairs": n,
        "cos_w_d_mean": float(np.mean(cosines_arr)) if n else float("nan"),
        "cos_w_d_median": float(np.median(cosines_arr)) if n else float("nan"),
        "cos_w_d_std": float(np.std(cosines_arr)) if n else float("nan"),
        "abs_cos_w_d_mean": actual_abs_mean,
        "random_abs_cos_mean": rand_mean,
        "random_abs_cos_std": rand_std,
        "random_abs_cos_p50": float(np.median(rand_arr)) if len(rand_arr) else float("nan"),
        "random_abs_cos_p95": float(np.percentile(rand_arr, 95)) if len(rand_arr) else float("nan"),
        "random_abs_cos_p99": float(np.percentile(rand_arr, 99)) if len(rand_arr) else float("nan"),
        "z_score_vs_random": z_score,
        "d_dim": d_dim,
        "n_random_per_pair": n_rand,
        "expected_abs_cos_random": float(np.sqrt(2.0 / (np.pi * d_dim))),
        "corr_probe_vs_di_projection": corr_probe_di,
        "corr_trans_vs_di_projection": corr_trans_di,
        "trans_b_frac_at_l_star": float(np.mean(tm > 0)) if n else 0.0,
        "probe_b_frac_at_l_star": float(np.mean(pm > 0)) if n else 0.0,
        "di_proj_pos_frac_at_l_star": float(np.mean(dp > 0)) if n else 0.0,
    }
    return summary, details


def plot_bridging(details: List[Dict], out_dir: str, title_prefix: str):
    if not HAS_MPL or not details:
        return
    os.makedirs(out_dir, exist_ok=True)

    # scatter: probe margin vs d_i projection
    pm = np.array([d["probe_margin_l_star"] for d in details])
    dp = np.array([d["di_projection_l_star"] for d in details])
    tm = np.array([d["trans_margin_l_star"] for d in details])

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    ax = axes[0]
    ax.scatter(dp, pm, c="#2ca02c", alpha=0.7, s=30, edgecolor="white")
    ax.axhline(0, color="gray", lw=0.5, ls="--")
    ax.axvline(0, color="gray", lw=0.5, ls="--")
    r = np.corrcoef(dp, pm)[0, 1] if len(dp) > 2 else 0
    ax.set_xlabel("d_i · h_{l*}  (unembedding-axis projection)")
    ax.set_ylabel("Linear probe margin at l*")
    ax.set_title(f"Linear probe vs d_i projection (r={r:.3f})")
    ax.grid(True, alpha=0.2)

    ax = axes[1]
    ax.scatter(dp, tm, c="#1f77b4", alpha=0.7, s=30, edgecolor="white")
    ax.axhline(0, color="gray", lw=0.5, ls="--")
    ax.axvline(0, color="gray", lw=0.5, ls="--")
    r2 = np.corrcoef(dp, tm)[0, 1] if len(dp) > 2 else 0
    ax.set_xlabel("d_i · h_{l*}  (unembedding-axis projection)")
    ax.set_ylabel("Translation probe margin at l*")
    ax.set_title(f"Translation probe vs d_i projection (r={r2:.3f})")
    ax.grid(True, alpha=0.2)

    plt.suptitle(f"{title_prefix}: bridging analysis at evidence peak l*",
                 fontweight="bold")
    plt.tight_layout()
    fp = os.path.join(out_dir, "fig_bridging_scatter.png")
    plt.savefig(fp, dpi=160, bbox_inches="tight"); plt.close()
    print(f"Saved: {fp}")


# ─────────────────────────────────────────────────────────────────────────────
#  Multi-axis hook for combined V+D intervention
# ─────────────────────────────────────────────────────────────────────────────

class MultiAxisHookContext:
    """Suppress negative residual-update component along MULTIPLE directions.

    For each direction d_k, independently applies:
        if ⟨Δh, d_k⟩ < 0:  Δh' -= λ * ⟨Δh, d_k⟩ / ‖d_k‖² · d_k
    """

    def __init__(self, model, target_pos: int, target_layers,
                 directions: List[torch.Tensor], lam: float = 1.0):
        from ekc_circuit_utils import find_decoder_layers
        self.layers = find_decoder_layers(model)
        self.target_pos = int(target_pos)
        self.target_layers = set(int(l) for l in target_layers)
        self.lam = float(lam)
        self.dirs = [(d.to(torch.float32).detach(),
                      float((d * d).sum().clamp_min(1e-12)))
                     for d in directions]
        self._handles = []

    def __enter__(self):
        for ell, layer in enumerate(self.layers):
            self._handles.append(
                layer.register_forward_hook(self._make_hook(ell)))
        return self

    def __exit__(self, *exc):
        for h in self._handles:
            try: h.remove()
            except Exception: pass
        self._handles = []

    def _make_hook(self, layer_idx: int):
        tp = self.target_pos
        in_window = layer_idx in self.target_layers
        dirs = self.dirs
        lam = self.lam

        def hook(_module, inputs, output):
            if not in_window:
                return None
            h_in = inputs[0] if isinstance(inputs, tuple) else inputs
            if isinstance(output, tuple):
                h_out = output[0]; tail = output[1:]
            else:
                h_out = output; tail = None
            if h_out.dim() < 3 or h_out.shape[1] <= tp:
                return None
            delta = (h_out[0, tp, :].detach().to(torch.float32)
                     - h_in[0, tp, :].detach().to(torch.float32))
            correction = torch.zeros_like(delta)
            for d_dir, d_nsq in dirs:
                dd = d_dir.to(delta.device)
                s = float((delta * dd).sum().item())
                if s < 0:
                    correction = correction + (lam * s / d_nsq) * dd
            if correction.abs().max() < 1e-12:
                return None
            new_h_out = h_out.clone()
            new_h_out[0, tp, :] = (new_h_out[0, tp, :]
                                   - correction.to(h_out.device, dtype=h_out.dtype))
            if tail is not None:
                return (new_h_out,) + tail
            return new_h_out
        return hook


# ─────────────────────────────────────────────────────────────────────────────
#  Experiment 2: Unified dose-response sweep  (λ × {D, V, V+D})
# ─────────────────────────────────────────────────────────────────────────────

def _get_v_direction(linear_w: np.ndarray, l_star: int,
                     device: str) -> torch.Tensor:
    """Return normalised V-direction (probe weight at l*)."""
    w = torch.tensor(linear_w[l_star], dtype=torch.float32, device=device)
    return w / torch.linalg.norm(w).clamp_min(1e-12)


def _find_l_star(tau_up, tau_down, R_i):
    if R_i is not None and tau_up >= 0 and tau_down > tau_up:
        cands = list(range(tau_up, min(tau_down, len(R_i))))
        if cands:
            return int(cands[np.argmax([R_i[l] for l in cands])])
    if tau_up >= 0 and tau_down > tau_up:
        return (tau_up + tau_down) // 2
    return -1


def _make_ctx(model, cond, target_pos, W, d_dir, v_dir, lam):
    """Return a context manager for the given condition string."""
    from ekc_trajectory_intervention import TrajectoryHookContext
    if cond == "D_only":
        return TrajectoryHookContext(
            model, target_pos=target_pos, target_layers=W,
            d_dir=d_dir, mode="suppress_negative", lam=lam)
    elif cond == "V_only":
        return TrajectoryHookContext(
            model, target_pos=target_pos, target_layers=W,
            d_dir=v_dir, mode="suppress_negative", lam=lam)
    else:
        return MultiAxisHookContext(
            model, target_pos=target_pos, target_layers=W,
            directions=[d_dir, v_dir], lam=lam)


@torch.no_grad()
def dose_response_sweep(
    model, tokenizer, triplets: Dict[str, Any],
    traj_lookup: Dict, ekc_id_to_idx: Dict, ekc_R: Optional[np.ndarray],
    linear_w: Optional[np.ndarray],
    device: str, max_length: int, gen_max_tokens: int,
    lambdas: Sequence[float], window_mode: str, scheme: str,
    do_s_plus: bool = True,
) -> Tuple[Dict[str, Any], List[Dict]]:
    """Sweep λ × {D_only, V_only, V+D} and collect metrics.

    If ``linear_w`` is None, only D_only is run (backward-compatible).
    """
    from tqdm import tqdm
    from ekc_trajectory_intervention import (
        get_d_direction, build_real_window,
        measure_post_margin, greedy_with_hook, behavior_label,
    )
    from ekc_circuit_utils import tokenize_with_truncation, find_decoder_layers

    n_layers = len(find_decoder_layers(model))
    usable_ids = sorted(triplets.keys())
    cond_names = ["D_only", "V_only", "V_plus_D"] if linear_w is not None else ["D_only"]

    # {(cond, lam): counters}
    agg: Dict[Tuple[str, float], Dict] = {}
    for cond in cond_names:
        for lam in lambdas:
            agg[(cond, lam)] = dict(n=0, sign=0, fb=0, beh=0, sp=0, sp_tot=0)

    per_pair_all: List[Dict] = []

    for sid in tqdm(usable_ids, desc="dose sweep", leave=False):
        trip = triplets[sid]
        s_minus = trip["s_minus"]["prompt"]
        ga, gb = trip["gold_a"], trip["gold_b"]
        d_info = get_d_direction(tokenizer, model, ga, gb)
        if d_info is None:
            continue
        d_dir, a_div, b_div = d_info

        meta = traj_lookup.get(sid, {})
        tau_up = meta.get("tau_up", -1)
        tau_down = meta.get("tau_down", -1)
        R_i = None
        if ekc_R is not None and sid in ekc_id_to_idx:
            R_i = ekc_R[ekc_id_to_idx[sid]]

        W = build_real_window(tau_down, n_layers, mode=window_mode,
                              tau_up=tau_up, R_per_layer=R_i)
        if not W:
            continue

        l_star = _find_l_star(tau_up, tau_down, R_i)
        v_dir = None
        if linear_w is not None and 0 <= l_star < linear_w.shape[0]:
            v_dir = _get_v_direction(linear_w, l_star, device)

        full_t, P = tokenize_with_truncation(tokenizer, s_minus, max_length, device)
        target_pos = P - 1

        m_base, _, _, _ = measure_post_margin(
            model, tokenizer, s_minus, max_length, device,
            a_div, b_div, hook_ctx=None)

        for lam in lambdas:
            for cond in cond_names:
                if cond != "D_only" and v_dir is None:
                    continue

                ctx_m = _make_ctx(model, cond, target_pos, W, d_dir, v_dir, lam)
                m_int, _, _, _ = measure_post_margin(
                    model, tokenizer, s_minus, max_length, device,
                    a_div, b_div, hook_ctx=ctx_m)

                ctx_g = _make_ctx(model, cond, target_pos, W, d_dir, v_dir, lam)
                txt = greedy_with_hook(
                    model, tokenizer, s_minus, max_length, device,
                    hook_ctx=ctx_g, max_new_tokens=gen_max_tokens)
                label = behavior_label(txt, ga, gb)

                sf = (m_base < 0) and (m_int > 0)
                fb = m_int > 0
                beh = (label == "b")
                a = agg[(cond, lam)]
                a["n"] += 1; a["sign"] += int(sf)
                a["fb"] += int(fb); a["beh"] += int(beh)

                rec = {
                    "id": sid, "cond": cond, "lam": lam,
                    "base_margin": float(m_base),
                    "int_margin": float(m_int),
                    "dM": float(m_int - m_base),
                    "label": label, "text": txt[:200],
                    "sign_flipped": sf, "forced_b": fb,
                }

                if do_s_plus and "s_plus" in trip and trip["s_plus"].get("prompt"):
                    s_plus = trip["s_plus"]["prompt"]
                    _ft_p, P_p = tokenize_with_truncation(
                        tokenizer, s_plus, max_length, device)
                    tp_p = P_p - 1
                    ctx_sp = _make_ctx(model, cond, tp_p, W, d_dir, v_dir, lam)
                    txt_sp = greedy_with_hook(
                        model, tokenizer, s_plus, max_length, device,
                        hook_ctx=ctx_sp, max_new_tokens=gen_max_tokens)
                    sp_ok = (behavior_label(txt_sp, ga, gb) == "a")
                    a["sp_tot"] += 1; a["sp"] += int(sp_ok)
                    rec["splus_preserved"] = sp_ok

                per_pair_all.append(rec)

    # Build summary: {cond: {per_lambda: {lam: {...}}}}
    summary: Dict[str, Any] = {}
    for cond in cond_names:
        pl = {}
        for lam in lambdas:
            a = agg[(cond, lam)]
            n = max(1, a["n"])
            pl[str(lam)] = {
                "n_pairs": a["n"],
                "sign_flip_rate": a["sign"] / n,
                "forced_binary_rate": a["fb"] / n,
                "behavioral_rescue_rate": a["beh"] / n,
                "splus_preservation_rate": a["sp"] / max(1, a["sp_tot"]),
            }
        summary[cond] = {"per_lambda": pl}
    return summary, per_pair_all


def plot_dose_response(summary: Dict, out_path: str, title: str):
    """Plot dose-response curves for each condition (D, V, V+D)."""
    if not HAS_MPL:
        return
    cond_names = [c for c in ["D_only", "V_only", "V_plus_D"] if c in summary]
    if not cond_names:
        return

    metric_defs = [
        ("sign_flip_rate", "Sign flip"),
        ("forced_binary_rate", "P(b)>P(a)"),
        ("behavioral_rescue_rate", "Rescue ŷ=b"),
        ("splus_preservation_rate", "s+ preservation"),
    ]
    cond_styles = {
        "D_only":   {"color": "#1f77b4", "ls": "-",  "marker": "o", "label": "D-axis"},
        "V_only":   {"color": "#2ca02c", "ls": "--", "marker": "s", "label": "V-axis"},
        "V_plus_D": {"color": "#d62728", "ls": "-.", "marker": "^", "label": "V+D"},
    }

    n_metrics = len(metric_defs)
    fig, axes = plt.subplots(1, n_metrics, figsize=(4.5 * n_metrics, 4.5),
                             sharey=True)
    if n_metrics == 1:
        axes = [axes]

    all_lams = set()
    for cond in cond_names:
        all_lams.update(float(k) for k in summary[cond].get("per_lambda", {}))
    lams = sorted(all_lams)
    if len(lams) < 2:
        plt.close(); return

    for j, (mk, mlabel) in enumerate(metric_defs):
        ax = axes[j]
        for cond in cond_names:
            sty = cond_styles.get(cond, {})
            pl = summary[cond].get("per_lambda", {})
            vals = [pl.get(str(l), {}).get(mk, 0) for l in lams]
            ax.plot(lams, vals,
                    color=sty.get("color", "gray"),
                    ls=sty.get("ls", "-"),
                    marker=sty.get("marker", "o"),
                    label=sty.get("label", cond),
                    lw=2, ms=6)
        ax.set_xlabel("λ", fontsize=10)
        ax.set_title(mlabel, fontsize=11)
        ax.set_xticks(lams)
        ax.set_ylim(-0.05, 1.1)
        ax.grid(True, alpha=0.2)
        if j == 0:
            ax.set_ylabel("Rate", fontsize=10)
            ax.legend(fontsize=8)

    plt.suptitle(title, fontsize=12, fontweight="bold")
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.savefig(out_path, dpi=160, bbox_inches="tight"); plt.close()
    print(f"Saved: {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
#  Setup helpers
# ─────────────────────────────────────────────────────────────────────────────

def _load_triplets(args):
    """Reconstruct C_recollapse + F_N triplets from cached data."""
    from multihop_data_loader import load_samples
    from evidence_knowledge_competition import (
        rebuild_triplet_with_explicit_gold_b, load_responses_from_jsonl,
    )

    cell = f"{args.model_short}_{args.dataset}"

    # trajectory metadata
    traj_npz = os.path.join(args.traj_root, cell, "ekc_trajectory_per_pair.npz")
    tz = np.load(traj_npz, allow_pickle=True)
    traj_ids = np.asarray(tz["ids"], dtype=object)
    sub_group = np.asarray(tz[f"{args.scheme}_sub_group"], dtype=object)
    tau_up_arr = np.asarray(tz[f"{args.scheme}_tau_up"], dtype=np.int32)
    tau_down_arr = np.asarray(tz[f"{args.scheme}_tau_down"], dtype=np.int32)

    # EKC data
    ekc_npz_path = os.path.join(args.ekc_root, cell, "ekc_per_pair.npz")
    ekc = np.load(ekc_npz_path, allow_pickle=True)
    ekc_ids = np.asarray(ekc["ids"], dtype=object)
    ekc_id_to_idx = {str(x): j for j, x in enumerate(ekc_ids)}
    R_key = f"R_{args.scheme}"
    ekc_R = ekc[R_key] if R_key in ekc.files else None
    gold_b_map = {str(i): str(a) for i, a in
                  zip(ekc["ids"], np.asarray(ekc["gold_b"], dtype=object))}

    # build traj_lookup
    traj_lookup = {}
    for i, sid in enumerate(traj_ids):
        sid_s = str(sid)
        R_i = ekc_R[ekc_id_to_idx[sid_s]] if (ekc_R is not None and sid_s in ekc_id_to_idx) else None
        traj_lookup[sid_s] = {
            "tau_up": int(tau_up_arr[i]),
            "tau_down": int(tau_down_arr[i]),
            "R_per_layer": R_i,
        }
    crec_ids = set(str(x) for x in traj_ids[sub_group == "C_recollapse"])
    fn_ids = set(str(x) for x in traj_ids[sub_group == "F_N"])

    # reconstruct triplets
    tri_jsonl = os.path.join(args.tri_support_root, cell,
                             "tri_support_per_pair.jsonl")
    responses = load_responses_from_jsonl(tri_jsonl)
    samples = load_samples(args.dataset,
                           sample_size=max(500, args.n_pairs_max * 5),
                           seed=args.seed)
    raw_by_id = {str(s["id"]): s for s in samples}
    triplets = {}
    fn_triplets = {}
    for rid, resp in responses.items():
        rid = str(rid)
        gb = gold_b_map.get(rid)
        raw = raw_by_id.get(rid)
        if not gb or not raw:
            continue
        t = rebuild_triplet_with_explicit_gold_b(raw, gb)
        if not t:
            continue
        if rid in crec_ids:
            triplets[rid] = t
        elif rid in fn_ids:
            fn_triplets[rid] = t

    usable = dict(list(sorted(triplets.items()))[:args.n_pairs_max])
    fn_usable = dict(list(sorted(fn_triplets.items()))[:args.n_pairs_max])
    return usable, fn_usable, traj_lookup, ekc_id_to_idx, ekc_R


# ─────────────────────────────────────────────────────────────────────────────
#  CLI + main
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Bridging analysis + dose-response sweep")
    p.add_argument("--model_name", required=True)
    p.add_argument("--model_short", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--torch_dtype", default="bfloat16")

    p.add_argument("--ekc_root", default="outputs/ekc_matrix")
    p.add_argument("--traj_root", default="outputs/ekc_trajectory")
    p.add_argument("--tri_support_root", default="outputs/tri_support_matrix")
    p.add_argument("--tuned_lens_dir", default="",
                   help="Dir with tuned_lens_probes.npz (for bridging)")
    p.add_argument("--scheme", default="mean")
    p.add_argument("--window_mode", default="evidence_peak")
    p.add_argument("--n_pairs_max", type=int, default=80)
    p.add_argument("--max_new_tokens", type=int, default=12)
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--lambdas", default="0.5,1.0,1.5,2.0,3.0",
                   help="Comma-separated λ values for dose-response")
    p.add_argument("--skip_bridging", action="store_true")
    p.add_argument("--skip_dose", action="store_true")
    p.add_argument("--skip_s_plus", action="store_true",
                   help="Skip s+ preservation in dose-response (faster)")
    p.add_argument("--skip_v_axis", action="store_true",
                   help="Skip V/V+D axes in dose-response (D-only)")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from layer_tri_support import _auto_max_length
    from ekc_circuit_utils import find_decoder_layers

    cell = f"{args.model_short}_{args.dataset}"
    lambdas = [float(x) for x in args.lambdas.split(",")]

    # resolve tuned_lens_dir
    if not args.tuned_lens_dir:
        args.tuned_lens_dir = f"outputs/ekc_tuned_lens/{cell}"

    # load triplets
    print(f"Loading triplets for {cell} ...")
    triplets, fn_triplets, traj_lookup, ekc_id_to_idx, ekc_R = _load_triplets(args)
    print(f"  Usable C_recollapse pairs: {len(triplets)}")
    print(f"  Usable F_N pairs (for probe training): {len(fn_triplets)}")

    # load model
    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16}
    torch_dtype = dtype_map.get(args.torch_dtype, torch.bfloat16)
    print(f"Loading model: {args.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name, torch_dtype=torch_dtype,
        device_map=args.device, trust_remote_code=True)
    model.eval()
    max_length = _auto_max_length(args.dataset, args.model_name)
    n_layers = len(find_decoder_layers(model))

    bridging_summary = {}
    dose_summary = {}

    # ── Experiment 1: Bridging ────────────────────────────────────────────
    if not args.skip_bridging:
        probes_path = os.path.join(args.tuned_lens_dir, "tuned_lens_probes.npz")
        print(f"\n── Experiment 1: Bridging analysis ─────────────────────")
        bridging_summary, bridging_details = bridging_analysis(
            model, tokenizer, triplets, fn_triplets,
            probes_path, traj_lookup,
            args.device, max_length)

        if bridging_summary:
            bp = os.path.join(args.out_dir, "bridging_summary.json")
            with open(bp, "w") as f:
                json.dump(bridging_summary, f, indent=2, default=str)
            print(f"Saved: {bp}")

            dp = os.path.join(args.out_dir, "bridging_per_pair.jsonl")
            with open(dp, "w") as f:
                for d in bridging_details:
                    f.write(json.dumps(d, default=str) + "\n")
            print(f"Saved: {dp}")

            bs = bridging_summary
            print(f"\n  Bridging: n={bs['n_pairs']},  d={bs.get('d_dim','?')}")
            print(f"    cos(w_l*, d_i): mean={bs['cos_w_d_mean']:.3f}  "
                  f"median={bs['cos_w_d_median']:.3f}")
            print(f"    |cos(V, D)| actual          = {bs.get('abs_cos_w_d_mean', float('nan')):.4f}")
            print(f"    |cos(rand, D)| 1k baseline  = {bs.get('random_abs_cos_mean', float('nan')):.4f}"
                  f" ± {bs.get('random_abs_cos_std', float('nan')):.4f}")
            print(f"    expected √(2/πd)            = {bs.get('expected_abs_cos_random', float('nan')):.4f}")
            print(f"    z-score (actual vs random)   = {bs.get('z_score_vs_random', float('nan')):.2f}")
            print(f"    corr(probe_margin, d_i·h)  = {bs['corr_probe_vs_di_projection']:.3f}")
            print(f"    corr(trans_margin, d_i·h)  = {bs['corr_trans_vs_di_projection']:.3f}")
            print(f"    trans reads b at l*         = {bs['trans_b_frac_at_l_star']:.1%}")
            print(f"    probe reads b at l*         = {bs['probe_b_frac_at_l_star']:.1%}")
            print(f"    d_i·h > 0 at l*             = {bs['di_proj_pos_frac_at_l_star']:.1%}")

            plot_bridging(
                bridging_details, args.out_dir,
                f"{cell}")
        else:
            print("  Bridging analysis returned empty — insufficient data.")

    # ── Experiment 2: Unified dose-response (λ × {D, V, V+D}) ──────────
    if not args.skip_dose:
        # load or train probes for V-axis
        lw = None
        if not args.skip_v_axis:
            probes_path = os.path.join(args.tuned_lens_dir, "tuned_lens_probes.npz")
            if os.path.isfile(probes_path):
                lw = np.load(probes_path)["linear_w"]
            else:
                print(f"  Probes not found — training from F_N ...")
                H_fn, nl = _capture_all_hidden_states(
                    model, tokenizer, fn_triplets, args.device, max_length,
                    desc="F_N hidden states")
                from ekc_circuit_utils import find_lm_head
                W_U_cpu = find_lm_head(model).weight.detach().cpu().to(torch.float32).numpy()
                _, lw, _ = _train_probes_from_fn(
                    fn_triplets, H_fn, tokenizer, W_U_cpu, nl + 1)
                del H_fn
                if lw is None:
                    print("  WARNING: probe training failed — D-only mode")

        axes_str = "D, V, V+D" if lw is not None else "D-only"
        print(f"\n── Experiment 2: Dose-response (λ={lambdas}, axes={axes_str}) ──")
        dose_summary, dose_pairs = dose_response_sweep(
            model, tokenizer, triplets, traj_lookup,
            ekc_id_to_idx, ekc_R, lw,
            args.device, max_length, args.max_new_tokens,
            lambdas=lambdas, window_mode=args.window_mode,
            scheme=args.scheme, do_s_plus=not args.skip_s_plus)

        dp = os.path.join(args.out_dir, "dose_response_summary.json")
        with open(dp, "w") as f:
            json.dump(dose_summary, f, indent=2, default=str)
        print(f"Saved: {dp}")

        pp = os.path.join(args.out_dir, "dose_response_per_pair.jsonl")
        with open(pp, "w") as f:
            for d in dose_pairs:
                f.write(json.dumps(d, default=str, ensure_ascii=False) + "\n")
        print(f"Saved: {pp}")

        cond_names = [c for c in ["D_only", "V_only", "V_plus_D"]
                      if c in dose_summary]
        for cond in cond_names:
            pl = dose_summary[cond].get("per_lambda", {})
            print(f"\n  [{cond}]")
            print(f"  {'λ':>5}  {'sign_flip':>10}  {'P(b)>P(a)':>10}  "
                  f"{'rescue':>8}  {'s+_pres':>8}")
            for l in sorted(float(k) for k in pl.keys()):
                d = pl[str(l)]
                spp = d.get("splus_preservation_rate", float("nan"))
                print(f"  {l:>5.1f}  {d['sign_flip_rate']:>10.1%}  "
                      f"{d['forced_binary_rate']:>10.1%}  "
                      f"{d['behavioral_rescue_rate']:>8.1%}  "
                      f"{spp:>8.1%}")

        plot_dose_response(
            dose_summary,
            os.path.join(args.out_dir, "fig_dose_response.png"),
            f"{cell}: dose-response (D / V / V+D × λ)")

    # ── Combined summary ──────────────────────────────────────────────────
    combined = {
        "cell": cell,
        "model": args.model_name,
        "n_pairs": len(triplets),
        "window_mode": args.window_mode,
        "lambdas": lambdas,
        "bridging": bridging_summary,
        "dose_response": dose_summary,
    }
    cp = os.path.join(args.out_dir, "bridging_dose_combined.json")
    with open(cp, "w") as f:
        json.dump(combined, f, indent=2, default=str)
    print(f"\nSaved: {cp}")


if __name__ == "__main__":
    main()
