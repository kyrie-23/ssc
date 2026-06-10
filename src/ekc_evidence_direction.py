"""
ekc_evidence_direction.py — Causal Evidence Direction via s⁻ vs s⁰ contrast.

Defines the per-layer **evidence direction** as the mean causal effect of
adding counter-evidence to the context:

    V_l^ev = (1/|F_N|) Σ_{i ∈ F_N} (h_{i,l}^{s⁻} − h_{i,l}^{s⁰})

This direction has a clean causal interpretation ("what evidence adds to
the representation") and does NOT depend on final-layer outcomes.

Three analyses:

  1. **Alignment with old linear probe**:
     cos(V_l^ev, w_l)  per layer — checks if the Ridge probe weight
     happens to point in the evidence direction.

  2. **Alignment with unembedding axis**:
     cos(V_l^ev, d_i)  per example — bridges latent evidence axis to the
     manifest logit-difference direction.

  3. **Evidence-direction intervention (dose-response)**:
     Use V_l^ev (normalised) as the intervention axis.
     Sweep λ ∈ {0.5, 1.0, 1.5, 2.0, 3.0} and report sign-flip / forced-
     binary / behavioral rescue / s+ preservation.

Usage::

    python ekc_evidence_direction.py \\
        --model_name Qwen/Qwen2.5-7B-Instruct --model_short qwen \\
        --dataset hotpot --out_dir outputs/ekc_evidence_dir/qwen_hotpot \\
        --n_pairs_max 200 --lambdas 0.5,1.0,1.5,2.0,3.0
"""
from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from tqdm import tqdm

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
#  Hidden-state capture
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def capture_readout_hidden_states(
    model, tokenizer, prompt: str, max_length: int, device: str,
) -> Optional[np.ndarray]:
    """Forward pass; extract h_l at readout pos for every layer.
    Returns (L+1, d) float32 or None on failure."""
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
    H = torch.stack([h[0, readout_pos, :] for h in hs])
    H_np = H.detach().cpu().to(torch.float32).numpy()
    del out, hs
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return H_np


# ─────────────────────────────────────────────────────────────────────────────
#  Compute evidence direction
# ─────────────────────────────────────────────────────────────────────────────

def compute_evidence_direction(
    H_sminus: np.ndarray,   # (N_fn, L+1, d)
    H_snull: np.ndarray,    # (N_fn, L+1, d)
) -> np.ndarray:
    """V_l^ev = mean(h^{s⁻} − h^{s⁰}) per layer.  Returns (L+1, d)."""
    diff = H_sminus - H_snull
    return diff.mean(axis=0).astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
#  Analysis 1: cos(V_l^ev, w_l) per layer
# ─────────────────────────────────────────────────────────────────────────────

def alignment_with_probe(
    V_ev: np.ndarray,       # (L+1, d)
    linear_w: np.ndarray,   # (L+1, d)
) -> np.ndarray:
    """Per-layer cosine similarity between evidence direction and probe."""
    L = V_ev.shape[0]
    cos = np.zeros(L, dtype=np.float32)
    for l in range(L):
        v_norm = np.linalg.norm(V_ev[l])
        w_norm = np.linalg.norm(linear_w[l])
        if v_norm < 1e-12 or w_norm < 1e-12:
            cos[l] = 0.0
        else:
            cos[l] = float(np.dot(V_ev[l], linear_w[l]) / (v_norm * w_norm))
    return cos


# ─────────────────────────────────────────────────────────────────────────────
#  Analysis 2: cos(V_l*^ev, d_i) per C_recollapse example
# ─────────────────────────────────────────────────────────────────────────────

def alignment_with_d(
    V_ev: np.ndarray,       # (L+1, d)
    W_U: torch.Tensor,      # (V, d)
    tokenizer,
    triplets: Dict[str, Any],
    traj_lookup: Dict,
    device: str,
) -> Tuple[Dict[str, Any], List[Dict]]:
    """For each C_recollapse example, compute cos(V_{l*}^ev, d_i)."""
    cosines = []
    details = []
    for sid, trip in triplets.items():
        ga, gb = trip["gold_a"], trip["gold_b"]
        try:
            a_div, b_div, _ = candidate_first_div_token_ids(tokenizer, ga, gb)
        except Exception:
            continue
        if a_div < 0 or b_div < 0 or a_div == b_div:
            continue

        meta = traj_lookup.get(sid, {})
        tau_up = meta.get("tau_up", -1)
        tau_down = meta.get("tau_down", -1)
        R_i = meta.get("R_per_layer", None)

        if tau_up < 0 or tau_down <= tau_up:
            continue

        if R_i is not None and len(R_i) > 0:
            cands = list(range(tau_up, min(tau_down, len(R_i))))
            l_star = int(cands[np.argmax([R_i[l] for l in cands])]) if cands else (tau_up + tau_down) // 2
        else:
            l_star = (tau_up + tau_down) // 2

        if l_star >= V_ev.shape[0]:
            continue

        v_l = V_ev[l_star]
        v_norm = np.linalg.norm(v_l)
        if v_norm < 1e-12:
            continue

        d_i_raw = (W_U[b_div] - W_U[a_div]).to(torch.float32)
        d_norm = torch.linalg.norm(d_i_raw).clamp_min(1e-12)
        d_i = (d_i_raw / d_norm).cpu().numpy()

        cos_val = float(np.dot(v_l / v_norm, d_i))
        cosines.append(cos_val)
        details.append({
            "id": sid, "l_star": l_star,
            "tau_up": tau_up, "tau_down": tau_down,
            "cos_Vev_d": cos_val,
        })

    arr = np.array(cosines, dtype=np.float64) if cosines else np.array([])
    summary = {
        "n_pairs": len(cosines),
        "cos_Vev_d_mean": float(arr.mean()) if len(arr) else float("nan"),
        "cos_Vev_d_median": float(np.median(arr)) if len(arr) else float("nan"),
        "cos_Vev_d_std": float(arr.std()) if len(arr) else float("nan"),
        "abs_cos_Vev_d_mean": float(np.abs(arr).mean()) if len(arr) else float("nan"),
    }
    return summary, details


# ─────────────────────────────────────────────────────────────────────────────
#  Analysis 3: Dose-response with V^ev as intervention axis
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def dose_response_evidence_direction(
    model, tokenizer,
    crec_triplets: Dict[str, Any],
    traj_lookup: Dict,
    ekc_id_to_idx: Dict,
    ekc_R: Optional[np.ndarray],
    V_ev: np.ndarray,
    device: str, max_length: int, gen_max_tokens: int,
    lambdas: Sequence[float],
    window_mode: str,
    scheme: str,
    do_s_plus: bool = True,
) -> Tuple[Dict[str, Any], List[Dict]]:
    """Dose sweep with Ev-axis, D-axis, and Ev+D combined."""
    from ekc_trajectory_intervention import (
        get_d_direction, build_real_window,
        measure_post_margin, greedy_with_hook, behavior_label,
        TrajectoryHookContext,
    )
    from ekc_bridging_dose import MultiAxisHookContext

    n_layers = len(find_decoder_layers(model))
    cond_names = ["D_only", "Ev_only", "Ev_plus_D"]

    agg: Dict[Tuple[str, float], Dict] = {}
    for cond in cond_names:
        for lam in lambdas:
            agg[(cond, lam)] = dict(n=0, sign=0, fb=0, beh=0, sp=0, sp_tot=0)

    per_pair: List[Dict] = []

    for sid in tqdm(sorted(crec_triplets.keys()), desc="Ev-dose sweep"):
        trip = crec_triplets[sid]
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

        # Evidence-peak layer for selecting the V^ev direction
        if R_i is not None and tau_up >= 0 and tau_down > tau_up:
            cands = list(range(tau_up, min(tau_down, len(R_i))))
            l_star = int(cands[np.argmax([R_i[l] for l in cands])]) if cands else (tau_up + tau_down) // 2
        elif tau_up >= 0 and tau_down > tau_up:
            l_star = (tau_up + tau_down) // 2
        else:
            continue

        if l_star >= V_ev.shape[0]:
            continue

        v_ev_raw = torch.tensor(V_ev[l_star], dtype=torch.float32, device=device)
        v_ev_norm = torch.linalg.norm(v_ev_raw).clamp_min(1e-12)
        ev_dir = v_ev_raw / v_ev_norm

        full_t, P = tokenize_with_truncation(tokenizer, s_minus, max_length, device)
        target_pos = P - 1

        m_base, _, _, _ = measure_post_margin(
            model, tokenizer, s_minus, max_length, device,
            a_div, b_div, hook_ctx=None)

        for lam in lambdas:
            for cond in cond_names:
                if cond == "D_only":
                    ctx = TrajectoryHookContext(
                        model, target_pos=target_pos, target_layers=W,
                        d_dir=d_dir, mode="suppress_negative", lam=lam)
                elif cond == "Ev_only":
                    ctx = TrajectoryHookContext(
                        model, target_pos=target_pos, target_layers=W,
                        d_dir=ev_dir, mode="suppress_negative", lam=lam)
                else:
                    ctx = MultiAxisHookContext(
                        model, target_pos=target_pos, target_layers=W,
                        directions=[d_dir, ev_dir], lam=lam)

                m_int, _, _, _ = measure_post_margin(
                    model, tokenizer, s_minus, max_length, device,
                    a_div, b_div, hook_ctx=ctx)

                if cond == "D_only":
                    ctx_g = TrajectoryHookContext(
                        model, target_pos=target_pos, target_layers=W,
                        d_dir=d_dir, mode="suppress_negative", lam=lam)
                elif cond == "Ev_only":
                    ctx_g = TrajectoryHookContext(
                        model, target_pos=target_pos, target_layers=W,
                        d_dir=ev_dir, mode="suppress_negative", lam=lam)
                else:
                    ctx_g = MultiAxisHookContext(
                        model, target_pos=target_pos, target_layers=W,
                        directions=[d_dir, ev_dir], lam=lam)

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

                    if cond == "D_only":
                        ctx_sp = TrajectoryHookContext(
                            model, target_pos=tp_p, target_layers=W,
                            d_dir=d_dir, mode="suppress_negative", lam=lam)
                    elif cond == "Ev_only":
                        ctx_sp = TrajectoryHookContext(
                            model, target_pos=tp_p, target_layers=W,
                            d_dir=ev_dir, mode="suppress_negative", lam=lam)
                    else:
                        ctx_sp = MultiAxisHookContext(
                            model, target_pos=tp_p, target_layers=W,
                            directions=[d_dir, ev_dir], lam=lam)

                    txt_sp = greedy_with_hook(
                        model, tokenizer, s_plus, max_length, device,
                        hook_ctx=ctx_sp, max_new_tokens=gen_max_tokens)
                    sp_ok = (behavior_label(txt_sp, ga, gb) == "a")
                    a["sp_tot"] += 1; a["sp"] += int(sp_ok)
                    rec["splus_preserved"] = sp_ok

                per_pair.append(rec)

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
    return summary, per_pair


# ─────────────────────────────────────────────────────────────────────────────
#  Plotting
# ─────────────────────────────────────────────────────────────────────────────

def plot_alignment_per_layer(
    cos_ev_w: np.ndarray,
    V_ev_norms: np.ndarray,
    out_path: str, title: str,
) -> None:
    if not HAS_MPL:
        return
    L = len(cos_ev_w)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

    ax = axes[0]
    ax.plot(range(L), cos_ev_w, lw=1.8, color="#1f77b4")
    ax.axhline(0, color="gray", lw=0.5, ls="--")
    ax.set_xlabel("Layer ℓ")
    ax.set_ylabel("cos(V_ℓ^ev, w_ℓ)")
    ax.set_title("Evidence dir vs linear probe weight")
    ax.grid(True, alpha=0.2)

    ax = axes[1]
    ax.plot(range(L), V_ev_norms, lw=1.8, color="#2ca02c")
    ax.set_xlabel("Layer ℓ")
    ax.set_ylabel("‖V_ℓ^ev‖")
    ax.set_title("Evidence direction magnitude")
    ax.grid(True, alpha=0.2)

    plt.suptitle(title, fontweight="bold")
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.savefig(out_path, dpi=160, bbox_inches="tight"); plt.close()
    print(f"Saved: {out_path}")


def plot_dose_response(summary: Dict, out_path: str, title: str):
    if not HAS_MPL:
        return
    cond_names = [c for c in ["D_only", "Ev_only", "Ev_plus_D"] if c in summary]
    if not cond_names:
        return

    metric_defs = [
        ("sign_flip_rate", "Sign flip"),
        ("forced_binary_rate", "P(b)>P(a)"),
        ("behavioral_rescue_rate", "Rescue ŷ=b"),
        ("splus_preservation_rate", "s+ preservation"),
    ]
    cond_styles = {
        "D_only":     {"color": "#1f77b4", "ls": "-",  "marker": "o", "label": "D-axis (u_b−u_a)"},
        "Ev_only":    {"color": "#2ca02c", "ls": "--", "marker": "s", "label": "Ev-axis (causal)"},
        "Ev_plus_D":  {"color": "#d62728", "ls": "-.", "marker": "^", "label": "Ev+D"},
    }

    n_m = len(metric_defs)
    fig, axes = plt.subplots(1, n_m, figsize=(4.5 * n_m, 4.5), sharey=True)
    if n_m == 1:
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
#  Data loading (reused from ekc_bridging_dose.py pattern)
# ─────────────────────────────────────────────────────────────────────────────

def _load_data(args):
    """Load trajectory metadata, EKC data, and reconstruct triplets."""
    cell = f"{args.model_short}_{args.dataset}"

    traj_npz = os.path.join(args.traj_root, cell, "ekc_trajectory_per_pair.npz")
    tz = np.load(traj_npz, allow_pickle=True)
    traj_ids = np.asarray(tz["ids"], dtype=object)
    sub_group = np.asarray(tz[f"{args.scheme}_sub_group"], dtype=object)
    tau_up_arr = np.asarray(tz[f"{args.scheme}_tau_up"], dtype=np.int32)
    tau_down_arr = np.asarray(tz[f"{args.scheme}_tau_down"], dtype=np.int32)

    ekc_npz_path = os.path.join(args.ekc_root, cell, "ekc_per_pair.npz")
    ekc = np.load(ekc_npz_path, allow_pickle=True)
    ekc_ids = np.asarray(ekc["ids"], dtype=object)
    ekc_id_to_idx = {str(x): j for j, x in enumerate(ekc_ids)}
    R_key = f"R_{args.scheme}"
    ekc_R = ekc[R_key] if R_key in ekc.files else None
    gold_b_map = {str(i): str(a) for i, a in
                  zip(ekc["ids"], np.asarray(ekc["gold_b"], dtype=object))}

    traj_lookup = {}
    for i, sid in enumerate(traj_ids):
        sid_s = str(sid)
        R_i = ekc_R[ekc_id_to_idx[sid_s]] if (ekc_R is not None and sid_s in ekc_id_to_idx) else None
        traj_lookup[sid_s] = {
            "tau_up": int(tau_up_arr[i]),
            "tau_down": int(tau_down_arr[i]),
            "R_per_layer": R_i,
        }
    fn_ids = set(str(x) for x in traj_ids[sub_group == "F_N"])
    crec_ids = set(str(x) for x in traj_ids[sub_group == "C_recollapse"])

    tri_jsonl = os.path.join(args.tri_support_root, cell,
                             "tri_support_per_pair.jsonl")
    responses = load_responses_from_jsonl(tri_jsonl)
    samples = load_samples(args.dataset,
                           sample_size=max(500, args.n_pairs_max * 5),
                           seed=args.seed)
    raw_by_id = {str(s["id"]): s for s in samples}

    fn_triplets: Dict[str, Any] = {}
    crec_triplets: Dict[str, Any] = {}
    for rid, resp in responses.items():
        rid = str(rid)
        gb = gold_b_map.get(rid)
        raw = raw_by_id.get(rid)
        if not gb or not raw:
            continue
        t = rebuild_triplet_with_explicit_gold_b(raw, gb)
        if not t:
            continue
        if rid in fn_ids:
            fn_triplets[rid] = t
        elif rid in crec_ids:
            crec_triplets[rid] = t

    fn_usable = dict(list(sorted(fn_triplets.items()))[:args.n_pairs_max])
    crec_usable = dict(list(sorted(crec_triplets.items()))[:args.n_pairs_max])
    return fn_usable, crec_usable, traj_lookup, ekc_id_to_idx, ekc_R


# ─────────────────────────────────────────────────────────────────────────────
#  CLI + main
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Causal evidence direction via s⁻ vs s⁰ contrast")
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
                   help="Dir with tuned_lens_probes.npz (for cos with w_l)")
    p.add_argument("--scheme", default="mean")
    p.add_argument("--window_mode", default="evidence_peak")
    p.add_argument("--n_pairs_max", type=int, default=200)
    p.add_argument("--max_new_tokens", type=int, default=12)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lambdas", default="0.5,1.0,1.5,2.0,3.0")
    p.add_argument("--skip_dose", action="store_true")
    p.add_argument("--skip_s_plus", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    cell = f"{args.model_short}_{args.dataset}"
    lambdas = [float(x) for x in args.lambdas.split(",")]

    if not args.tuned_lens_dir:
        args.tuned_lens_dir = f"outputs/ekc_tuned_lens/{cell}"

    # ── Load data ──────────────────────────────────────────────────────────
    print(f"Loading data for {cell} ...")
    fn_triplets, crec_triplets, traj_lookup, ekc_id_to_idx, ekc_R = _load_data(args)
    print(f"  F_N: {len(fn_triplets)},  C_recollapse: {len(crec_triplets)}")

    # ── Load model ─────────────────────────────────────────────────────────
    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16,
                 "float32": torch.float32}
    torch_dtype = dtype_map.get(args.torch_dtype, torch.bfloat16)
    print(f"Loading model: {args.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name, torch_dtype=torch_dtype,
        device_map=args.device, trust_remote_code=True)
    model.eval()
    max_length = _auto_max_length(args.dataset, args.model_name)
    n_layers = len(find_decoder_layers(model))
    W_U = find_lm_head(model).weight.detach().to(torch.float32).to(args.device)
    d_model = W_U.shape[1]
    print(f"  n_layers={n_layers}  d_model={d_model}")

    # ── Phase 1: capture h^{s⁻} and h^{s⁰} for F_N ───────────────────────
    print(f"\nCapturing paired hidden states (s⁻ and s⁰) for {len(fn_triplets)} F_N examples ...")
    fn_ids_sorted = sorted(fn_triplets.keys())
    H_sminus_list = []
    H_snull_list = []
    fn_valid_ids = []

    for sid in tqdm(fn_ids_sorted, desc="F_N paired capture"):
        trip = fn_triplets[sid]
        H_m = capture_readout_hidden_states(
            model, tokenizer, trip["s_minus"]["prompt"], max_length, args.device)
        H_n = capture_readout_hidden_states(
            model, tokenizer, trip["s_null"]["prompt"], max_length, args.device)
        if H_m is None or H_n is None:
            continue
        if H_m.shape[0] != n_layers + 1 or H_n.shape[0] != n_layers + 1:
            continue
        H_sminus_list.append(H_m)
        H_snull_list.append(H_n)
        fn_valid_ids.append(sid)

    H_sminus = np.stack(H_sminus_list)   # (N_fn, L+1, d)
    H_snull = np.stack(H_snull_list)     # (N_fn, L+1, d)
    print(f"  Valid F_N pairs: {len(fn_valid_ids)} / {len(fn_ids_sorted)}")

    # ── Phase 2: compute V_l^ev ────────────────────────────────────────────
    V_ev = compute_evidence_direction(H_sminus, H_snull)  # (L+1, d)
    V_ev_norms = np.linalg.norm(V_ev, axis=1)
    print(f"\nEvidence direction computed:  shape={V_ev.shape}")
    print(f"  ‖V_l^ev‖ range: [{V_ev_norms.min():.3f}, {V_ev_norms.max():.3f}]")
    print(f"  Peak layer: {np.argmax(V_ev_norms)} "
          f"(‖V‖={V_ev_norms.max():.3f})")

    # Save evidence direction
    ev_path = os.path.join(args.out_dir, "evidence_direction.npz")
    np.savez_compressed(ev_path,
                        V_ev=V_ev,
                        V_ev_norms=V_ev_norms,
                        fn_valid_ids=np.array(fn_valid_ids, dtype=object),
                        n_fn_used=len(fn_valid_ids))
    print(f"Saved: {ev_path}")

    # ── Analysis 1: cos(V_l^ev, w_l) ──────────────────────────────────────
    cos_ev_w = None
    probes_path = os.path.join(args.tuned_lens_dir, "tuned_lens_probes.npz")
    if os.path.isfile(probes_path):
        pz = np.load(probes_path)
        linear_w = pz["linear_w"]
        cos_ev_w = alignment_with_probe(V_ev, linear_w)
        print(f"\ncos(V_l^ev, w_l):")
        step = max(1, len(cos_ev_w) // 10)
        for l in range(0, len(cos_ev_w), step):
            print(f"  Layer {l:3d}: {cos_ev_w[l]:+.4f}")
        print(f"  Mean: {cos_ev_w.mean():+.4f}")
    else:
        print(f"\nProbe weights not found at {probes_path} — skipping Analysis 1")

    # ── Analysis 2: cos(V_{l*}^ev, d_i) for C_recollapse ──────────────────
    print(f"\nAnalysis 2: cos(V_l*^ev, d_i) for {len(crec_triplets)} C_recollapse ...")
    bridging_summary, bridging_details = alignment_with_d(
        V_ev, W_U, tokenizer, crec_triplets, traj_lookup, args.device)
    if bridging_summary.get("n_pairs", 0) > 0:
        bs = bridging_summary
        print(f"  n={bs['n_pairs']}")
        print(f"  cos(V^ev, d_i): mean={bs['cos_Vev_d_mean']:+.4f}  "
              f"median={bs['cos_Vev_d_median']:+.4f}  "
              f"std={bs['cos_Vev_d_std']:.4f}")
        print(f"  |cos|: {bs['abs_cos_Vev_d_mean']:.4f}")

    # ── Analysis 3: Dose-response with Ev-axis ────────────────────────────
    dose_summary = {}
    dose_pairs = []
    if not args.skip_dose and len(crec_triplets) > 0:
        print(f"\nAnalysis 3: Dose-response (λ={lambdas}) ...")
        dose_summary, dose_pairs = dose_response_evidence_direction(
            model, tokenizer, crec_triplets,
            traj_lookup, ekc_id_to_idx, ekc_R,
            V_ev, args.device, max_length, args.max_new_tokens,
            lambdas=lambdas, window_mode=args.window_mode,
            scheme=args.scheme, do_s_plus=not args.skip_s_plus)

        for cond in ["D_only", "Ev_only", "Ev_plus_D"]:
            if cond not in dose_summary:
                continue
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

    # ── Save everything ────────────────────────────────────────────────────
    combined = {
        "cell": cell,
        "model": args.model_name,
        "n_fn_used": len(fn_valid_ids),
        "n_crec_pairs": len(crec_triplets),
        "V_ev_peak_layer": int(np.argmax(V_ev_norms)),
        "V_ev_peak_norm": float(V_ev_norms.max()),
        "cos_Vev_wl_per_layer": cos_ev_w.tolist() if cos_ev_w is not None else None,
        "cos_Vev_wl_mean": float(cos_ev_w.mean()) if cos_ev_w is not None else None,
        "bridging_Vev_d": bridging_summary,
        "dose_response": dose_summary,
    }
    sp = os.path.join(args.out_dir, "evidence_direction_summary.json")
    with open(sp, "w") as f:
        json.dump(combined, f, indent=2, default=str)
    print(f"\nSaved: {sp}")

    if bridging_details:
        bp = os.path.join(args.out_dir, "bridging_Vev_per_pair.jsonl")
        with open(bp, "w") as f:
            for d in bridging_details:
                f.write(json.dumps(d, default=str) + "\n")
        print(f"Saved: {bp}")

    if dose_pairs:
        dp = os.path.join(args.out_dir, "dose_Ev_per_pair.jsonl")
        with open(dp, "w") as f:
            for d in dose_pairs:
                f.write(json.dumps(d, default=str, ensure_ascii=False) + "\n")
        print(f"Saved: {dp}")

        dp2 = os.path.join(args.out_dir, "dose_Ev_summary.json")
        with open(dp2, "w") as f:
            json.dump(dose_summary, f, indent=2, default=str)
        print(f"Saved: {dp2}")

    # ── Plots ──────────────────────────────────────────────────────────────
    if cos_ev_w is not None:
        plot_alignment_per_layer(
            cos_ev_w, V_ev_norms,
            os.path.join(args.out_dir, "fig_Vev_alignment.png"),
            f"{cell}: evidence direction alignment")

    if dose_summary:
        plot_dose_response(
            dose_summary,
            os.path.join(args.out_dir, "fig_dose_Ev.png"),
            f"{cell}: dose-response (D / Ev / Ev+D × λ)")

    print("\n── Done ──")


if __name__ == "__main__":
    main()
