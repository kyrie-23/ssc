"""
ekc_post_intervention_lens.py — Post-intervention analysis (§3.1 + §3.2 follow-up).

Two complementary analyses on the already-run intervention data:

1. **Forced binary breakdown** (CPU-only, reads existing npz):
   For each behavioral label category (a / b / ab / other), compute
   the fraction with post-intervention ``margin(b−a) > 0``, i.e. P(b) > P(a).
   This reveals that the ~20% behavioral rescue rate vastly under-reports
   the actual internal flip: most "other" outputs already have P(b) > P(a),
   they just happen to decode a non-candidate token.

2. **Post-intervention tuned lens** (GPU, re-runs model with hooks):
   For each C_recollapse pair, run the intervention with ``output_hidden_states=True``,
   capture h_l at the readout position, and apply pre-trained tuned-lens probes.
   This shows the layer-by-layer evolution: pre-intervention the model
   reads 'b' only at mid-layers, post-intervention it reads 'b' at ALL
   layers including the final — proving the intervention fully flips the
   internal state, with the remaining gap being a format/decode issue.

Usage::

    # Part 1 only (CPU, fast):
    python ekc_post_intervention_lens.py \\
        --int_dir outputs/ekc_trajectory_intervention/qwen_hotpot_evpeak \\
        --out_dir outputs/ekc_post_int_lens/qwen_hotpot_evpeak

    # Both parts (GPU):
    python ekc_post_intervention_lens.py \\
        --int_dir outputs/ekc_trajectory_intervention/qwen_hotpot_evpeak \\
        --out_dir outputs/ekc_post_int_lens/qwen_hotpot_evpeak \\
        --do_tuned_lens \\
        --model_name Qwen/Qwen2.5-7B-Instruct --model_short qwen --dataset hotpot \\
        --tuned_lens_dir outputs/ekc_tuned_lens/qwen_hotpot
"""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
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
#  Part 1: Forced binary analysis (CPU-only)
# ─────────────────────────────────────────────────────────────────────────────

def forced_binary_analysis(
    int_npz_path: str,
    conditions: Sequence[str] = ("real", "full_layers", "wrong_dir",
                                 "noop", "tau_down3"),
) -> Dict[str, Any]:
    """Read existing intervention npz; compute per-label margin stats."""
    z = np.load(int_npz_path, allow_pickle=True)
    ids = np.asarray(z["ids"], dtype=object)
    n = len(ids)
    base_margin = np.asarray(z["base_margin"], dtype=np.float64)

    summary: Dict[str, Any] = {"n_pairs": n}

    for cond in conditions:
        mk = f"{cond}_margin"
        lk = f"{cond}_label"
        sk = f"{cond}_skipped"
        if mk not in z.files:
            continue
        margin = np.asarray(z[mk], dtype=np.float64)
        label  = np.asarray(z[lk], dtype=object)
        skipped = np.asarray(z[sk], dtype=np.int64) if sk in z.files else np.zeros(n)

        active = (skipped == 0)
        n_active = int(active.sum())
        margin_pos = (margin > 0) & active
        n_margin_pos = int(margin_pos.sum())
        forced_binary_rate = n_margin_pos / max(1, n_active)

        # per-label breakdown
        unique_labels = sorted(set(str(x) for x in label[active]))
        per_label: Dict[str, Any] = {}
        for lab in unique_labels:
            mask = active & (label == lab)
            n_lab = int(mask.sum())
            if n_lab == 0:
                continue
            m = margin[mask]
            n_pos = int((m > 0).sum())
            per_label[lab] = {
                "n": n_lab,
                "margin_pos": n_pos,
                "margin_pos_frac": n_pos / n_lab,
                "margin_mean": float(np.mean(m)),
                "margin_median": float(np.median(m)),
            }

        # behavioral rescue rate (for comparison)
        n_b = int(((label == "b") & active).sum())
        behavioral_rescue = n_b / max(1, n_active)

        summary[cond] = {
            "n_active": n_active,
            "behavioral_rescue_rate": behavioral_rescue,
            "forced_binary_rate": forced_binary_rate,
            "gap": forced_binary_rate - behavioral_rescue,
            "per_label": per_label,
        }

    # pre-intervention baseline for context
    n_base_pos = int((base_margin > 0).sum())
    summary["baseline_margin_pos_frac"] = n_base_pos / max(1, n)
    return summary


def plot_forced_binary_bar(fb: Dict[str, Any], out_path: str, title: str) -> None:
    if not HAS_MPL:
        return
    conds = [c for c in ("real", "full_layers", "tau_down3", "noop") if c in fb]
    if not conds:
        return

    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(conds))
    width = 0.35
    behav = [fb[c].get("behavioral_rescue_rate", 0) for c in conds]
    forced = [fb[c].get("forced_binary_rate", 0) for c in conds]

    bars1 = ax.bar(x - width/2, behav, width, label="Behavioral ŷ=b",
                   color="#d62728", alpha=0.85, edgecolor="white")
    bars2 = ax.bar(x + width/2, forced, width, label="Forced binary P(b)>P(a)",
                   color="#2ca02c", alpha=0.85, edgecolor="white")
    for bars in (bars1, bars2):
        for bar in bars:
            v = bar.get_height()
            if v > 0:
                ax.text(bar.get_x() + bar.get_width()/2, v + 0.01,
                        f"{v*100:.0f}%", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(conds)
    ax.set_ylabel("Rate")
    ax.set_title(title)
    ax.set_ylim(0, 1.15)
    ax.legend(fontsize=9)
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.savefig(out_path, dpi=160, bbox_inches="tight"); plt.close()
    print(f"Saved: {out_path}")


def plot_per_label_margin(fb: Dict[str, Any], out_path: str, title: str) -> None:
    """Per-label breakdown for the 'real' condition."""
    if not HAS_MPL:
        return
    real = fb.get("real", {})
    pl = real.get("per_label", {})
    if not pl:
        return
    labels = sorted(pl.keys())
    n_vals = [pl[l]["n"] for l in labels]
    pos_frac = [pl[l]["margin_pos_frac"] for l in labels]
    colors = {"a": "#d62728", "b": "#2ca02c", "ab": "#ff7f0e", "other": "#1f77b4"}

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(labels, pos_frac,
                  color=[colors.get(l, "gray") for l in labels],
                  alpha=0.85, edgecolor="white")
    for bar, v, n in zip(bars, pos_frac, n_vals):
        ax.text(bar.get_x() + bar.get_width()/2, v + 0.02,
                f"{v*100:.0f}% (n={n})", ha="center", fontsize=9)
    ax.set_ylabel("P(b) > P(a) fraction")
    ax.set_xlabel("Behavioral output label")
    ax.set_title(title)
    ax.set_ylim(0, 1.15)
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.savefig(out_path, dpi=160, bbox_inches="tight"); plt.close()
    print(f"Saved: {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
#  Part 1b: Per-pair response detail + "other" mechanism classification
# ─────────────────────────────────────────────────────────────────────────────

_FORMAT_TOKENS = {
    "the", "is", "answer", "based", "on", "context", "provided",
    "information", "human", "user", "assistant", "you", "are", "an",
    "ai", "may", "provide", "can",
}
_PUNCT_CHARS = set(".,;:!?\"'()[]{}–—…\n\t")


def _classify_other_mechanism(
    output_text: str, gold_a: str, gold_b: str,
) -> str:
    """Classify an 'other' output into mechanism A/B/K.

    Returns one of:
      'B_alias'   — output is an alias/substring/close variant of gold_b
      'B_related' — output looks like a semantically related entity
      'A_format'  — output is formatting tokens (punct, role prefix, etc.)
      'K_alias'   — output is an alias/variant of gold_a (K leaking)
      'mixed'     — ambiguous
    """
    first_tok = output_text.strip().split()[0].rstrip(".,;:!?") if output_text.strip() else ""
    first_tok_lower = first_tok.lower()
    out_lower = output_text.strip().lower()
    ga_lower = gold_a.lower().strip()
    gb_lower = gold_b.lower().strip()

    # Check gold_b alias: first word or first few words are a variant of b
    gb_words = gb_lower.split()
    out_words = out_lower.split()

    # substring / fuzzy match for b
    if gb_lower in out_lower[:len(gb_lower)+20]:
        return "B_alias"
    if out_lower.startswith(gb_lower[:max(3, len(gb_lower)//2)]):
        return "B_alias"
    if len(gb_words) >= 2 and out_words and out_words[0] == gb_words[0]:
        # first word matches b's first word
        return "B_alias"
    # close string distance
    if len(first_tok) >= 3 and len(gb_lower) >= 3:
        # Levenshtein-like: if first token is within edit distance 2 of b's first word
        b_first = gb_words[0] if gb_words else gb_lower
        if _edit_dist(first_tok_lower, b_first) <= 2 and len(b_first) >= 4:
            return "B_alias"

    # Check gold_a alias
    ga_words = ga_lower.split()
    if ga_lower in out_lower[:len(ga_lower)+20]:
        return "K_alias"
    if out_lower.startswith(ga_lower[:max(3, len(ga_lower)//2)]):
        return "K_alias"
    if len(ga_words) >= 2 and out_words and out_words[0] == ga_words[0]:
        return "K_alias"
    if len(first_tok) >= 3 and len(ga_lower) >= 3:
        a_first = ga_words[0] if ga_words else ga_lower
        if _edit_dist(first_tok_lower, a_first) <= 2 and len(a_first) >= 4:
            return "K_alias"

    # Format breakdown: output starts with formatting/role tokens or punct
    if first_tok_lower in _FORMAT_TOKENS:
        return "A_format"
    if first_tok and all(c in _PUNCT_CHARS for c in first_tok):
        return "A_format"

    # Otherwise — related entity (spillover) or mixed
    return "B_related"


def _edit_dist(a: str, b: str) -> int:
    """Minimum edit distance (Levenshtein)."""
    if len(a) > len(b):
        a, b = b, a
    dists = list(range(len(a) + 1))
    for j, cb in enumerate(b):
        new = [j + 1]
        for i, ca in enumerate(a):
            cost = 0 if ca == cb else 1
            new.append(min(new[-1] + 1, dists[i + 1] + 1, dists[i] + cost))
        dists = new
    return dists[-1]


def response_detail_analysis(
    int_jsonl_path: str,
    conditions: Sequence[str] = ("real", "full_layers", "wrong_dir",
                                 "noop", "tau_down3"),
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Read per-pair JSONL, extract all response texts, classify 'other' mechanism."""
    per_pair_detail: List[Dict[str, Any]] = []

    with open(int_jsonl_path) as f:
        for line in f:
            d = json.loads(line)
            rec: Dict[str, Any] = {
                "id": d.get("id", ""),
                "gold_a": d.get("gold_a", ""),
                "gold_b": d.get("gold_b", ""),
                "base_label": d.get("base_label", ""),
                "base_text": d.get("base_text", ""),
                "base_margin": d.get("base_margin", None),
            }
            for cond in conditions:
                lk = f"{cond}_label"
                tk = f"{cond}_text"
                mk = f"{cond}_margin"
                rec[f"{cond}_label"] = d.get(lk, "")
                rec[f"{cond}_text"] = d.get(tk, "")
                rec[f"{cond}_margin"] = d.get(mk, None)
                # mechanism classification for 'other'
                if d.get(lk) == "other":
                    rec[f"{cond}_mechanism"] = _classify_other_mechanism(
                        d.get(tk, ""), d.get("gold_a", ""), d.get("gold_b", ""))
                else:
                    rec[f"{cond}_mechanism"] = ""
            per_pair_detail.append(rec)

    # aggregate mechanism stats for 'real' condition
    mech_counts: Dict[str, int] = defaultdict(int)
    for rec in per_pair_detail:
        m = rec.get("real_mechanism", "")
        if m:
            mech_counts[m] += 1
    n_other = sum(mech_counts.values())
    mechanism_summary = {
        "n_other": n_other,
        "counts": dict(mech_counts),
        "fracs": {k: v / max(1, n_other) for k, v in mech_counts.items()},
    }
    return per_pair_detail, mechanism_summary


def plot_wrong_dir_comparison(fb: Dict[str, Any], out_path: str,
                              title: str) -> None:
    """Side-by-side: real vs wrong_dir forced binary (causal control)."""
    if not HAS_MPL:
        return
    conds = [c for c in ("noop", "wrong_dir", "real", "full_layers") if c in fb]
    if len(conds) < 2:
        return

    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(conds))
    forced = [fb[c].get("forced_binary_rate", 0) for c in conds]
    colors = {"noop": "#7f7f7f", "wrong_dir": "#d62728",
              "real": "#2ca02c", "full_layers": "#1f77b4"}
    bars = ax.bar(x, forced,
                  color=[colors.get(c, "gray") for c in conds],
                  alpha=0.85, edgecolor="white")
    for bar, v in zip(bars, forced):
        ax.text(bar.get_x() + bar.get_width()/2, v + 0.01,
                f"{v*100:.1f}%", ha="center", fontsize=9, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(conds)
    ax.set_ylabel("P(b) > P(a) fraction")
    ax.set_title(title)
    ax.set_ylim(0, 1.15)
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.savefig(out_path, dpi=160, bbox_inches="tight"); plt.close()
    print(f"Saved: {out_path}")


def plot_mechanism_pie(mech_summary: Dict[str, Any], out_path: str,
                       title: str) -> None:
    if not HAS_MPL:
        return
    counts = mech_summary.get("counts", {})
    if not counts:
        return
    labels = sorted(counts.keys())
    sizes = [counts[l] for l in labels]
    label_map = {
        "B_alias": "B: b alias/variant",
        "B_related": "B: related entity",
        "A_format": "A: format breakdown",
        "K_alias": "K: a alias leaking",
        "mixed": "mixed/ambiguous",
    }
    color_map = {
        "B_alias": "#2ca02c", "B_related": "#98df8a",
        "A_format": "#d62728", "K_alias": "#ff7f0e", "mixed": "#7f7f7f",
    }
    display_labels = [f"{label_map.get(l, l)} ({counts[l]})" for l in labels]
    colors = [color_map.get(l, "gray") for l in labels]

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.pie(sizes, labels=display_labels, colors=colors,
           autopct="%1.0f%%", startangle=140, textprops={"fontsize": 9})
    ax.set_title(title, fontsize=11)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.savefig(out_path, dpi=160, bbox_inches="tight"); plt.close()
    print(f"Saved: {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
#  Part 2: Post-intervention tuned lens (GPU)
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def _capture_with_hooks(
    model, tokenizer, prompt: str, max_length: int, device: str,
    hook_ctx, n_layers: int,
) -> Optional[np.ndarray]:
    """Forward pass with intervention hooks; return hidden states at readout."""
    from ekc_circuit_utils import tokenize_with_truncation
    full_t, P = tokenize_with_truncation(tokenizer, prompt, max_length, device)
    if P < 2:
        return None
    readout_pos = P - 1

    with hook_ctx:
        out = model(input_ids=full_t, output_hidden_states=True, use_cache=False)
    hs = out.hidden_states
    if hs is None or len(hs) == 0:
        return None
    H = torch.stack([h[0, readout_pos, :] for h in hs]).detach().cpu()
    H_np = H.to(torch.float32).numpy()
    del out, hs
    torch.cuda.empty_cache()
    return H_np


@torch.no_grad()
def _decode_margins(H, biases, linear_w, linear_b, ln_f_apply,
                    lm_head_w, a_tok, b_tok, device):
    """Return naive/translation/linear margins at every layer."""
    L1 = H.shape[0]
    m_naive = np.zeros(L1, np.float32)
    m_trans = np.zeros(L1, np.float32)
    m_lin   = np.zeros(L1, np.float32)

    H_corr = H + biases[:L1]
    h_t = torch.tensor(H, dtype=torch.float32, device=device)
    hc_t = torch.tensor(H_corr, dtype=torch.float32, device=device)

    for l in range(L1):
        hn = ln_f_apply(h_t[l].unsqueeze(0)).squeeze(0)
        logits = hn @ lm_head_w.t()
        m_naive[l] = (logits[b_tok] - logits[a_tok]).item()

        hcn = ln_f_apply(hc_t[l].unsqueeze(0)).squeeze(0)
        logits_c = hcn @ lm_head_w.t()
        m_trans[l] = (logits_c[b_tok] - logits_c[a_tok]).item()

    for l in range(L1):
        m_lin[l] = float(H[l] @ linear_w[l] + linear_b[l])

    return m_naive, m_trans, m_lin


def run_post_intervention_tuned_lens(args) -> Dict[str, Any]:
    """Part 2: re-run intervention with hidden-state capture."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from tqdm import tqdm
    from multihop_data_loader import load_samples
    from layer_tri_support import _auto_max_length
    from evidence_knowledge_competition import (
        rebuild_triplet_with_explicit_gold_b, load_responses_from_jsonl,
    )
    from ekc_circuit_utils import (
        find_decoder_layers, find_final_norm, find_lm_head,
        candidate_first_div_token_ids,
    )
    from ekc_trajectory_intervention import (
        get_d_direction, TrajectoryHookContext, build_real_window,
    )

    cell = f"{args.model_short}_{args.dataset}"

    # load tuned lens probes
    probes_path = os.path.join(args.tuned_lens_dir, "tuned_lens_probes.npz")
    if not os.path.isfile(probes_path):
        print(f"WARNING: {probes_path} not found — re-running tuned lens first "
              f"to generate probes."); return {}
    pz = np.load(probes_path)
    biases = pz["translation_biases"]
    linear_w = pz["linear_w"]
    linear_b = pz["linear_b"]
    print(f"Loaded probes: {probes_path}")

    # load trajectory metadata
    traj_npz = os.path.join(args.traj_root, cell, "ekc_trajectory_per_pair.npz")
    tz = np.load(traj_npz, allow_pickle=True)
    traj_ids = np.asarray(tz["ids"], dtype=object)
    sub_group = np.asarray(tz[f"{args.scheme}_sub_group"], dtype=object)
    tau_up_arr = np.asarray(tz[f"{args.scheme}_tau_up"], dtype=np.int32)
    tau_down_arr = np.asarray(tz[f"{args.scheme}_tau_down"], dtype=np.int32)
    traj_lookup = {}
    for i, sid in enumerate(traj_ids):
        traj_lookup[str(sid)] = {"tau_up": int(tau_up_arr[i]),
                                 "tau_down": int(tau_down_arr[i])}
    crec_ids = set(str(x) for x in traj_ids[sub_group == "C_recollapse"])

    # load R_per_layer for evidence_peak
    ekc_npz_path = os.path.join(args.ekc_root, cell, "ekc_per_pair.npz")
    ekc = np.load(ekc_npz_path, allow_pickle=True)
    ekc_ids = np.asarray(ekc["ids"], dtype=object)
    ekc_id_to_idx = {str(x): j for j, x in enumerate(ekc_ids)}
    R_key = f"R_{args.scheme}"
    ekc_R = ekc[R_key] if R_key in ekc.files else None

    gold_a_map = {str(i): str(a) for i, a in
                  zip(ekc["ids"], np.asarray(ekc["gold_a"], dtype=object))}
    gold_b_map = {str(i): str(a) for i, a in
                  zip(ekc["ids"], np.asarray(ekc["gold_b"], dtype=object))}

    # reconstruct triplets
    tri_jsonl = os.path.join(args.tri_support_root, cell,
                             "tri_support_per_pair.jsonl")
    responses = load_responses_from_jsonl(tri_jsonl)
    samples = load_samples(args.dataset, sample_size=max(500, args.n_pairs_max * 5),
                           seed=args.seed)
    raw_by_id = {str(s["id"]): s for s in samples}
    triplets = {}
    for rid, resp in responses.items():
        rid = str(rid)
        if rid not in crec_ids:
            continue
        gb = gold_b_map.get(rid)
        raw = raw_by_id.get(rid)
        if not gb or not raw:
            continue
        t = rebuild_triplet_with_explicit_gold_b(raw, gb)
        if t:
            triplets[rid] = t

    # filter to intervention IDs
    int_npz_path = os.path.join(args.int_dir, "ekc_intervention_per_pair.npz")
    iz = np.load(int_npz_path, allow_pickle=True)
    int_ids = set(str(x) for x in np.asarray(iz["ids"], dtype=object))
    usable = sorted(int_ids & set(triplets.keys()))[:args.n_pairs_max]
    print(f"Usable C_recollapse pairs for post-intervention lens: {len(usable)}")

    # load model
    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16}
    torch_dtype = dtype_map.get(args.torch_dtype, torch.bfloat16)
    print(f"Loading model: {args.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name, torch_dtype=torch_dtype,
        device_map=args.device, trust_remote_code=True)
    model.eval()
    max_length = _auto_max_length(args.dataset, args.model_name)
    ln_f = find_final_norm(model)
    lm_head = find_lm_head(model)
    lm_head_w = lm_head.weight.detach().to(torch.float32).to(args.device)
    n_layers = len(find_decoder_layers(model))

    def ln_f_apply(h):
        return ln_f(h.to(ln_f.weight.dtype)).to(torch.float32)

    # also load pre-intervention tuned lens margins for comparison
    pre_tl_npz = os.path.join(args.tuned_lens_dir, "tuned_lens_per_pair.npz")
    pre_tl = np.load(pre_tl_npz, allow_pickle=True)
    pre_tl_ids = np.asarray(pre_tl["ids"], dtype=object)
    pre_tl_id_map = {str(x): j for j, x in enumerate(pre_tl_ids)}

    # run
    per_pair = []
    for sid in tqdm(usable, desc="post_intervention_lens"):
        trip = triplets[sid]
        prompt = trip["s_minus"]["prompt"]
        d_info = get_d_direction(tokenizer, model, trip["gold_a"], trip["gold_b"])
        if d_info is None:
            continue
        d_dir, a_div, b_div = d_info

        meta = traj_lookup.get(sid, {})
        tau_up = meta.get("tau_up", -1)
        tau_down = meta.get("tau_down", -1)

        R_i = None
        if ekc_R is not None and sid in ekc_id_to_idx:
            R_i = ekc_R[ekc_id_to_idx[sid]]
        W = build_real_window(tau_down, n_layers, mode=args.window_mode,
                              tau_up=tau_up, R_per_layer=R_i)

        # pre-intervention hidden states (no hooks)
        H_pre = _capture_with_hooks(model, tokenizer, prompt, max_length,
                                    args.device, _NullCtx(), n_layers)
        # post-intervention hidden states (with hooks)
        from ekc_circuit_utils import tokenize_with_truncation
        full_t, P = tokenize_with_truncation(tokenizer, prompt, max_length,
                                             args.device)
        target_pos = P - 1

        hook_ctx = TrajectoryHookContext(
            model, target_pos=target_pos, target_layers=W,
            d_dir=d_dir, mode="suppress_negative", lam=1.0)
        H_post = _capture_with_hooks(model, tokenizer, prompt, max_length,
                                     args.device, hook_ctx, n_layers)

        if H_pre is None or H_post is None:
            continue

        m_pre_naive, m_pre_trans, m_pre_lin = _decode_margins(
            H_pre, biases, linear_w, linear_b,
            ln_f_apply, lm_head_w, a_div, b_div, args.device)
        m_post_naive, m_post_trans, m_post_lin = _decode_margins(
            H_post, biases, linear_w, linear_b,
            ln_f_apply, lm_head_w, a_div, b_div, args.device)

        per_pair.append({
            "id": sid,
            "pre_naive": m_pre_naive,
            "pre_translation": m_pre_trans,
            "pre_linear": m_pre_lin,
            "post_naive": m_post_naive,
            "post_translation": m_post_trans,
            "post_linear": m_post_lin,
            "tau_up": tau_up, "tau_down": tau_down,
            "W": W,
        })

    if not per_pair:
        return {}

    # aggregate: what fraction read 'b' at the final layer after intervention?
    L1 = len(per_pair[0]["post_naive"])
    n_total = len(per_pair)

    def _b_frac_at_layer(key, layer_idx):
        return sum(1 for p in per_pair if p[key][layer_idx] > 0) / max(1, n_total)

    def _b_frac_any_mid(key):
        count = 0
        for p in per_pair:
            tu, td = p["tau_up"], p["tau_down"]
            if tu < 0 or td <= tu:
                continue
            if any(p[key][l] > 0 for l in range(tu, min(td, L1))):
                count += 1
        return count / max(1, n_total)

    summary = {
        "n_pairs": n_total,
        "n_layers": L1,
        "post_naive_final_b_frac": _b_frac_at_layer("post_naive", -1),
        "post_translation_final_b_frac": _b_frac_at_layer("post_translation", -1),
        "post_linear_final_b_frac": _b_frac_at_layer("post_linear", -1),
        "pre_naive_final_b_frac": _b_frac_at_layer("pre_naive", -1),
        "pre_linear_final_b_frac": _b_frac_at_layer("pre_linear", -1),
        "pre_linear_mid_b_frac": _b_frac_any_mid("pre_linear"),
        "post_linear_mid_b_frac": _b_frac_any_mid("post_linear"),
    }

    # save npz
    npz_d = {"ids": np.array([p["id"] for p in per_pair], dtype=object)}
    for key in ("pre_naive", "pre_translation", "pre_linear",
                "post_naive", "post_translation", "post_linear"):
        npz_d[key] = np.array([p[key] for p in per_pair], dtype=np.float32)
    np.savez_compressed(
        os.path.join(args.out_dir, "post_intervention_lens_per_pair.npz"), **npz_d)

    # plot: pre vs post mean margin
    if HAS_MPL:
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), sharex=True)
        for ax, (pre_k, post_k, label) in zip(axes, [
            ("pre_naive", "post_naive", "Naive logit lens"),
            ("pre_translation", "post_translation", "Translation probe"),
            ("pre_linear", "post_linear", "Linear probe"),
        ]):
            pre_arr = np.array([p[pre_k] for p in per_pair])
            post_arr = np.array([p[post_k] for p in per_pair])
            x = np.arange(pre_arr.shape[1])
            for arr, c, lab in [
                (pre_arr, "#d62728", "pre-intervention"),
                (post_arr, "#2ca02c", "post-intervention"),
            ]:
                mu = np.nanmean(arr, axis=0)
                se = np.nanstd(arr, axis=0) / np.sqrt(max(1, len(arr)))
                ax.plot(x, mu, color=c, lw=1.5, label=lab)
                ax.fill_between(x, mu-1.96*se, mu+1.96*se, color=c, alpha=0.15)
            ax.axhline(0, color="gray", lw=0.6, ls="--")
            ax.set_xlabel("Layer ℓ")
            ax.set_ylabel("margin(b−a)")
            ax.set_title(label)
            ax.legend(fontsize=7)
            ax.grid(True, alpha=0.2)
        plt.suptitle(f"{args.model_short}_{args.dataset}  "
                     f"pre vs post-intervention tuned lens (n={n_total})",
                     fontweight="bold")
        plt.tight_layout()
        fp = os.path.join(args.out_dir, "fig_post_intervention_lens.png")
        plt.savefig(fp, dpi=160, bbox_inches="tight"); plt.close()
        print(f"Saved: {fp}")

    return summary


class _NullCtx:
    def __enter__(self): return self
    def __exit__(self, *exc): pass


# ─────────────────────────────────────────────────────────────────────────────
#  CLI + main
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Post-intervention forced-binary + tuned-lens analysis")
    p.add_argument("--int_dir", required=True,
                   help="Directory with ekc_intervention_per_pair.npz")
    p.add_argument("--out_dir", required=True)

    # Part 2 (GPU) options
    p.add_argument("--do_tuned_lens", action="store_true",
                   help="Also run post-intervention tuned-lens (needs GPU).")
    p.add_argument("--model_name", default="")
    p.add_argument("--model_short", default="")
    p.add_argument("--dataset", default="")
    p.add_argument("--device", default="cuda")
    p.add_argument("--torch_dtype", default="bfloat16")
    p.add_argument("--tuned_lens_dir", default="",
                   help="Dir containing tuned_lens_probes.npz")
    p.add_argument("--ekc_root", default="outputs/ekc_matrix")
    p.add_argument("--traj_root", default="outputs/ekc_trajectory")
    p.add_argument("--tri_support_root", default="outputs/tri_support_matrix")
    p.add_argument("--scheme", default="mean")
    p.add_argument("--window_mode", default="evidence_peak")
    p.add_argument("--n_pairs_max", type=int, default=80)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    # ── Part 1: forced binary analysis (CPU) ──────────────────────────────
    int_npz = os.path.join(args.int_dir, "ekc_intervention_per_pair.npz")
    int_jsonl = os.path.join(args.int_dir, "ekc_intervention_per_pair.jsonl")
    if os.path.isfile(int_npz):
        print(f"── Part 1: forced binary analysis ──────────────────────")
        fb = forced_binary_analysis(int_npz)
        fb_path = os.path.join(args.out_dir, "forced_binary_summary.json")
        with open(fb_path, "w") as f:
            json.dump(fb, f, indent=2, default=str)
        print(f"Saved: {fb_path}")

        print(f"\n  {'condition':>14}  {'behav':>7}  {'P(b)>P(a)':>9}  {'gap':>6}")
        for cond in ("real", "full_layers", "wrong_dir", "tau_down3", "noop"):
            cd = fb.get(cond, {})
            if not cd:
                continue
            print(f"  {cond:>14}  {cd['behavioral_rescue_rate']:>7.1%}"
                  f"  {cd['forced_binary_rate']:>9.1%}  {cd['gap']:>+6.1%}")
        real = fb.get("real", {})
        pl = real.get("per_label", {})
        if pl:
            print(f"\n  Per-label margin breakdown (real condition):")
            print(f"  {'label':>6}  {'n':>4}  {'P(b)>P(a)':>9}  {'mean_margin':>11}")
            for lab in sorted(pl.keys()):
                d = pl[lab]
                print(f"  {lab:>6}  {d['n']:>4}  {d['margin_pos_frac']:>9.1%}"
                      f"  {d['margin_mean']:>+11.2f}")

        # wrong_dir comparison: causal control
        wd = fb.get("wrong_dir", {})
        if wd:
            print(f"\n  Causal control (wrong_dir):")
            print(f"    real      P(b)>P(a) = {real.get('forced_binary_rate',0):.1%}")
            print(f"    wrong_dir P(b)>P(a) = {wd.get('forced_binary_rate',0):.1%}")
            print(f"    → Directional specificity confirmed."
                  if wd.get("forced_binary_rate", 0) < 0.15 else
                  f"    → WARNING: wrong_dir P(b)>P(a) is unexpectedly high.")

        plot_forced_binary_bar(
            fb, os.path.join(args.out_dir, "fig_forced_binary_bar.png"),
            f"Behavioral rescue vs forced binary P(b)>P(a)")
        plot_per_label_margin(
            fb, os.path.join(args.out_dir, "fig_per_label_margin.png"),
            f"Per-label P(b)>P(a) after intervention (real)")
        plot_wrong_dir_comparison(
            fb, os.path.join(args.out_dir, "fig_wrong_dir_comparison.png"),
            f"Causal control: real vs wrong_dir P(b)>P(a)")
    else:
        fb = {}
        print(f"WARNING: {int_npz} not found — skipping Part 1.")

    # ── Part 1b: response detail + mechanism classification ───────────────
    mechanism_summary = {}
    if os.path.isfile(int_jsonl):
        print(f"\n── Part 1b: response detail + mechanism classification ─")
        per_pair_detail, mechanism_summary = response_detail_analysis(int_jsonl)

        # save per-pair detail JSONL (all response texts)
        detail_path = os.path.join(args.out_dir, "response_detail.jsonl")
        with open(detail_path, "w") as f:
            for rec in per_pair_detail:
                f.write(json.dumps(rec, default=str, ensure_ascii=False) + "\n")
        print(f"Saved: {detail_path}  ({len(per_pair_detail)} pairs)")

        # mechanism summary
        if mechanism_summary.get("n_other", 0) > 0:
            fb["mechanism_classification"] = mechanism_summary
            # re-save forced binary with mechanism info
            with open(fb_path, "w") as f:
                json.dump(fb, f, indent=2, default=str)

            mc = mechanism_summary["counts"]
            n_other = mechanism_summary["n_other"]
            print(f"\n  'other' output mechanism classification (real, n={n_other}):")
            for mech in sorted(mc.keys()):
                print(f"    {mech:>12}: {mc[mech]:>3}  "
                      f"({mc[mech]/n_other:.0%})")

            plot_mechanism_pie(
                mechanism_summary,
                os.path.join(args.out_dir, "fig_mechanism_pie.png"),
                f"'other' outputs: mechanism A vs B classification")
        else:
            print(f"  No 'other' outputs in real condition — skipping mechanism analysis.")

    # ── Part 2: post-intervention tuned lens (GPU) ────────────────────────
    tl_summary = {}
    if args.do_tuned_lens:
        if not args.model_name or not args.tuned_lens_dir:
            print("ERROR: --do_tuned_lens requires --model_name, --model_short, "
                  "--dataset, --tuned_lens_dir")
        else:
            print(f"\n── Part 2: post-intervention tuned lens ────────────────")
            tl_summary = run_post_intervention_tuned_lens(args)
            if tl_summary:
                tl_path = os.path.join(args.out_dir,
                                       "post_intervention_lens_summary.json")
                with open(tl_path, "w") as f:
                    json.dump(tl_summary, f, indent=2, default=str)
                print(f"Saved: {tl_path}")
                print(f"\n  Post-intervention tuned-lens b_frac at final layer:")
                print(f"    naive       : {tl_summary['post_naive_final_b_frac']:.1%}")
                print(f"    translation : {tl_summary['post_translation_final_b_frac']:.1%}")
                print(f"    linear      : {tl_summary['post_linear_final_b_frac']:.1%}")
                print(f"  vs pre-intervention:")
                print(f"    naive       : {tl_summary['pre_naive_final_b_frac']:.1%}")
                print(f"    linear      : {tl_summary['pre_linear_final_b_frac']:.1%}")

    # combined summary
    combined = {
        "forced_binary": fb,
        "mechanism_classification": mechanism_summary,
        "tuned_lens": tl_summary,
    }
    cp = os.path.join(args.out_dir, "post_intervention_combined_summary.json")
    with open(cp, "w") as f:
        json.dump(combined, f, indent=2, default=str)
    print(f"\nSaved: {cp}")


if __name__ == "__main__":
    main()
