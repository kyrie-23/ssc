"""
layer_tri_support.py — Layer-by-layer Tri-Support SCC via Logit Lens
====================================================================

For each tri-support pair (S+/S−/S0), runs one forward pass per condition and
projects every intermediate layer's last-token hidden state through the final
LayerNorm + lm_head to obtain a per-layer first-token prediction. Each layer is
then evaluated as if it were a separate model under SCC framing:

    layer-ℓ predicts a   ⇔  the layer-ℓ argmax token == first token of gold a
    layer-ℓ predicts b   ⇔  layer-ℓ argmax token of S− differs from gold a
    layer-ℓ predicts neutral ⇔ layer-ℓ argmax token starts with an
                               uncertainty/abstain word (heuristic)

This implements the "Layer by Layer: Uncovering Hidden Representations" (logit-
lens) recipe applied to the SCC tri-support test, so we can pinpoint which depth
the local-evidence retention starts being lost.

Outputs (per-layer curves over ℓ ∈ [0, L]):
    error_rate_s_plus[ℓ]      P(layer-ℓ ≠ a | S+)
    scc_error_rate_s_minus[ℓ] P(layer-ℓ = a | S−)        ← high = no flip
    scc_error_rate_s_null[ℓ]  P(layer-ℓ commits | S0)
    flip_rate[ℓ]              P(layer-ℓ(S+)=a ∧ layer-ℓ(S−)≠a)
    s0_neutral_rate[ℓ]        P(layer-ℓ(S0)≈neutral)
    ideal_scc_rate[ℓ]         P(flip ∧ S0=neutral)
    rho_sup_{plus,minus,null}[ℓ] last_pos→support attention mass at layer ℓ
    delta_logp_a[ℓ]           log P_ℓ(a|S+) − log P_ℓ(a|S−)   (logit-lens delta)
    gamma_logp_a[ℓ]           log P_ℓ(a|S+) − log P_ℓ(a|S0)

Onset / peak scalars summarise where retention emerges and where it collapses.

Usage
-----
  python layer_tri_support.py \
      --model_name Qwen/Qwen2.5-7B-Instruct \
      --dataset hotpot --n_pairs 200

  bash sh/run_layer_tri_support_parallel.sh 0 1 2
"""

from __future__ import annotations

import argparse
import json
import os
import random
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from multihop_data_loader import load_samples
from hotpot_support_experiment import (
    build_tri_support_raw_samples,
    _normalize_text,
    _prompt_token_mask_from_spans,
)

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False


# ─────────────────────────────────────────────────────────────────────────────
#  Neutral / first-token heuristics for layer-wise classification
# ─────────────────────────────────────────────────────────────────────────────

# First-token heuristic for "layer is being neutral / uncertain". Logit-lens at
# any single token can only check the first token — so we approximate
# `_is_neutral_response` by detecting first-token starts of common abstain
# phrases. Designed to be conservative: only flags clear uncertainty starters.
_NEUTRAL_FIRST_WORDS = {
    "i", "based", "without", "unable", "uncertain", "unknown", "insufficient",
    "cannot", "can't", "no", "not", "there", "the", "neither", "none", "n/a",
    "unclear", "undetermined", "indeterminate", "unspecified",
}
# Less specific markers (require co-occurrence with explicit phrasing in
# multi-token gen) we treat as weaker. For first-token-only we still include
# them but downstream evaluation is conservative.

def _decode_token(tokenizer, tok_id: int) -> str:
    if tok_id < 0:
        return ""
    return tokenizer.decode([tok_id], skip_special_tokens=True).strip()


def _first_token_id(tokenizer, text: str) -> int:
    text = (text or "").strip()
    if not text:
        return -1
    ids = tokenizer.encode(text, add_special_tokens=False)
    return ids[0] if ids else -1


def _layer_token_says_a(tokenizer, layer_id: int, gold_first_id: int,
                        gold_text: str) -> bool:
    """layer-ℓ predicts gold answer a (first-token match, with normalized fallback)."""
    if layer_id == gold_first_id:
        return True
    layer_str = _decode_token(tokenizer, layer_id)
    gold_str = _decode_token(tokenizer, gold_first_id)
    if not layer_str or not gold_str:
        return False
    n_layer = _normalize_text(layer_str)
    n_gold = _normalize_text(gold_str)
    if not n_layer or not n_gold:
        return False
    # Match if either is a prefix of the other (first-token can be partial word).
    if n_layer == n_gold:
        return True
    if len(n_gold) >= 2 and len(n_layer) >= 2 and (
        n_gold.startswith(n_layer) or n_layer.startswith(n_gold)
    ):
        return True
    # Also try first-token of full gold text if available
    full_n = _normalize_text(gold_text)
    if full_n and (full_n.startswith(n_layer) and len(n_layer) >= 2):
        return True
    return False


def _layer_token_is_neutral(tokenizer, layer_id: int) -> bool:
    s = _decode_token(tokenizer, layer_id).lower().strip(' ,.;:!?"\'')
    if not s:
        return False
    if s in _NEUTRAL_FIRST_WORDS:
        return True
    # Allow leading punctuation/space stripped
    for w in _NEUTRAL_FIRST_WORDS:
        if s.startswith(w + " ") or s == w:
            return True
    return False


# ─────────────────────────────────────────────────────────────────────────────
#  Forward pass with per-layer logit lens + per-layer rho_sup
# ─────────────────────────────────────────────────────────────────────────────

def _find_decoder_layers(model):
    return (
        getattr(getattr(model, "model", None), "layers", None)
        or getattr(getattr(model, "transformer", None), "h", None)
        or []
    )


def _find_final_norm(model):
    """Return the model's final RMSNorm/LayerNorm before lm_head."""
    base = getattr(model, "model", model)
    for attr in ("norm", "final_layer_norm", "ln_f"):
        ln = getattr(base, attr, None)
        if ln is not None:
            return ln
    return None


def get_layer_predictions(
    model, tokenizer, prompt: str,
    support_spans: List[Tuple[int, int]],
    max_length: int, device: str,
    target_token_id: Optional[int] = None,
) -> Optional[Dict]:
    """
    Single forward pass on `prompt`. Returns:
      layer_token_ids[L+1]   argmax over vocab at last_pos for h_ℓ
      layer_logp_target[L+1] log P_ℓ(target_token_id at last_pos) if provided
      rho_per_layer[L]       last_pos → support attention mass at each layer
      seq_len, last_pos
    Uses an attention forward hook to (a) collect per-layer rho_sup and (b) free
    attn_weights immediately to keep peak memory ≈ O(seq²) not O(L × seq²).
    """
    enc = tokenizer(prompt, return_tensors="pt", truncation=True,
                    max_length=max_length, add_special_tokens=True)
    input_ids = enc["input_ids"].to(device)
    seq_len = int(input_ids.shape[1])
    if seq_len < 4:
        return None
    last_pos = seq_len - 1

    # Build support mask aligned with prompt_ids.
    sup_mask = _prompt_token_mask_from_spans(tokenizer, prompt, support_spans or [])
    if len(sup_mask) > seq_len:
        sup_mask = sup_mask[:seq_len]
    elif len(sup_mask) < seq_len:
        sup_mask = np.pad(sup_mask, (0, seq_len - len(sup_mask)))
    sup_idx = np.where(sup_mask)[0]
    sup_idx_t = (
        torch.from_numpy(sup_idx).to(device) if len(sup_idx) > 0 else None
    )

    rho_per_layer: List[float] = []

    def _attn_hook(module, inputs, output):
        if isinstance(output, tuple) and len(output) >= 2 and output[1] is not None:
            aw = output[1]                                 # (1, n_heads, seq, seq)
            row = aw[0].mean(dim=0)[last_pos]              # (seq,)
            if sup_idx_t is not None:
                rho = float(row.index_select(0, sup_idx_t).sum().detach().cpu())
            else:
                rho = 0.0
            rho_per_layer.append(rho)
            # Drop attn_weights so the original ~n_heads×seq² tensor can free.
            return (output[0], None) + tuple(output[2:])
        return output

    handles = []
    for layer in _find_decoder_layers(model):
        sa = getattr(layer, "self_attn", None) or getattr(layer, "attn", None)
        if sa is not None:
            handles.append(sa.register_forward_hook(_attn_hook))

    try:
        with torch.no_grad():
            out = model(
                input_ids=input_ids,
                output_hidden_states=True,
                output_attentions=True,
            )
    finally:
        for h in handles:
            h.remove()

    hidden_states = out.hidden_states          # tuple of L+1 (1, seq, hidden)
    if hidden_states is None or len(hidden_states) == 0:
        return None
    L_plus_1 = len(hidden_states)

    ln_f = _find_final_norm(model)
    lm_head = model.get_output_embeddings()    # nn.Linear: hidden → vocab

    layer_token_ids: List[int] = []
    layer_logp_target: List[float] = []
    layer_logp_top: List[float] = []

    with torch.no_grad():
        for ell in range(L_plus_1):
            h_last = hidden_states[ell][0, last_pos, :].unsqueeze(0)  # (1, hidden)
            if ln_f is not None:
                h_norm = ln_f(h_last)
            else:
                h_norm = h_last
            logits = lm_head(h_norm)[0].float()             # (vocab,)
            log_probs = torch.log_softmax(logits, dim=-1)
            top_id = int(log_probs.argmax().item())
            layer_token_ids.append(top_id)
            layer_logp_top.append(float(log_probs[top_id].item()))
            if target_token_id is not None and target_token_id >= 0:
                layer_logp_target.append(float(log_probs[target_token_id].item()))
            else:
                layer_logp_target.append(float("nan"))

    return {
        "layer_token_ids":   layer_token_ids,
        "layer_logp_target": layer_logp_target,
        "layer_logp_top":    layer_logp_top,
        "rho_per_layer":     rho_per_layer,
        "seq_len":           seq_len,
        "last_pos":          last_pos,
    }


# ─────────────────────────────────────────────────────────────────────────────
#  CLI / main
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Layer-by-layer tri-support via logit lens")
    p.add_argument("--model_name",     default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--model_short",    default="")
    p.add_argument("--device",         default="cuda")
    p.add_argument("--torch_dtype",    default="bfloat16",
                   choices=["float16", "bfloat16", "float32"])
    p.add_argument("--dataset",        default="hotpot",
                   choices=["hotpot", "2wikimultihop", "musique",
                            "counterfact", "knowledge_conflict"])
    p.add_argument("--dataset_path",   default="")
    p.add_argument("--dataset_config", default="distractor")
    p.add_argument("--n_pairs",        type=int, default=200)
    p.add_argument("--max_length",     type=int, default=0,
                   help="0 = auto (hotpot/2wiki=4096, musique=6144 for non-mistral, "
                        "musique=4096 for mistral).")
    p.add_argument("--seed",           type=int, default=42)
    p.add_argument("--out_dir",        default="outputs/layer_tri_support")
    return p.parse_args()


def _auto_max_length(dataset: str, model_name: str) -> int:
    if dataset == "musique":
        return 4096 if "mistral" in model_name.lower() else 6144
    return 4096


def main():
    args = parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)

    if args.max_length <= 0:
        args.max_length = _auto_max_length(args.dataset, args.model_name)
        print(f"[auto] max_length = {args.max_length} "
              f"(dataset={args.dataset}, model={args.model_name})")

    model_short = args.model_short or args.model_name.split("/")[-1].lower()[:8]
    out_dir = os.path.join(args.out_dir, f"{model_short}_{args.dataset}")
    os.makedirs(out_dir, exist_ok=True)

    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16,
             "float32": torch.float32}[args.torch_dtype]
    print(f"Loading model: {args.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name, torch_dtype=dtype, device_map=args.device,
        attn_implementation="eager", trust_remote_code=True,
    )
    model.eval()

    # ── load tri-support pairs ───────────────────────────────────────────────
    print(f"Loading {args.n_pairs} samples ({args.dataset}) ...")
    base_raw = load_samples(
        args.dataset, args.n_pairs, args.seed,
        short_answer_max_words=5,
        dataset_path=args.dataset_path or None,
        dataset_config=args.dataset_config,
    )
    plus_raw  = build_tri_support_raw_samples(base_raw, mode="plus")
    minus_raw = build_tri_support_raw_samples(base_raw, mode="minus")
    null_raw  = build_tri_support_raw_samples(base_raw, mode="null")
    plus_by_id  = {x["id"]: x for x in plus_raw}
    minus_by_id = {x["id"]: x for x in minus_raw}
    null_by_id  = {x["id"]: x for x in null_raw}

    # ── per-pair forward passes ──────────────────────────────────────────────
    all_records: List[Dict] = []
    L_total: Optional[int] = None
    n_dropped = 0

    for raw in tqdm(base_raw, desc="Layer logit-lens"):
        sid = raw["id"]
        if sid not in plus_by_id or sid not in minus_by_id or sid not in null_by_id:
            continue
        gold_a = raw["answer"]
        gold_a_first = _first_token_id(tokenizer, gold_a)
        if gold_a_first < 0:
            continue

        try:
            res_p = get_layer_predictions(
                model, tokenizer, plus_by_id[sid]["prompt"],
                plus_by_id[sid].get("prompt_support_spans", []),
                args.max_length, args.device, target_token_id=gold_a_first,
            )
            res_m = get_layer_predictions(
                model, tokenizer, minus_by_id[sid]["prompt"],
                minus_by_id[sid].get("prompt_support_spans", []),
                args.max_length, args.device, target_token_id=gold_a_first,
            )
            res_n = get_layer_predictions(
                model, tokenizer, null_by_id[sid]["prompt"],
                null_by_id[sid].get("prompt_support_spans", []),
                args.max_length, args.device, target_token_id=gold_a_first,
            )
        except torch.cuda.OutOfMemoryError:
            n_dropped += 1
            torch.cuda.empty_cache()
            continue

        if res_p is None or res_m is None or res_n is None:
            n_dropped += 1
            continue
        if L_total is None:
            L_total = len(res_p["layer_token_ids"])
        # Skip if any condition has different L (different model branch?)
        if not (len(res_p["layer_token_ids"]) == len(res_m["layer_token_ids"])
                == len(res_n["layer_token_ids"]) == L_total):
            continue

        all_records.append({
            "id":            sid,
            "gold_a":        gold_a,
            "gold_a_first":  gold_a_first,
            "p_first":       res_p["layer_token_ids"],
            "m_first":       res_m["layer_token_ids"],
            "n_first":       res_n["layer_token_ids"],
            "p_logp_a":      res_p["layer_logp_target"],
            "m_logp_a":      res_m["layer_logp_target"],
            "n_logp_a":      res_n["layer_logp_target"],
            "rho_p":         res_p["rho_per_layer"],
            "rho_m":         res_m["rho_per_layer"],
            "rho_n":         res_n["rho_per_layer"],
        })
        if torch.cuda.is_available() and len(all_records) % 8 == 0:
            torch.cuda.empty_cache()

    n_aligned = len(all_records)
    if n_aligned == 0 or L_total is None:
        raise RuntimeError(
            f"No aligned tri-support records collected (n_dropped={n_dropped}, "
            f"n_raw={len(base_raw)}). Try lower --max_length or fewer --n_pairs."
        )
    L = L_total
    L_attn = max(0, min(len(r["rho_p"]) for r in all_records))

    # ── aggregate per-layer ──────────────────────────────────────────────────
    err_p   = np.zeros(L)
    scc_m   = np.zeros(L)   # P(no flip | aligned)
    scc_n   = np.zeros(L)   # P(not neutral | aligned)
    flip    = np.zeros(L)
    s0_neu  = np.zeros(L)
    ideal   = np.zeros(L)
    rho_p   = np.zeros(L_attn)
    rho_m   = np.zeros(L_attn)
    rho_n   = np.zeros(L_attn)
    delta_logp = np.zeros(L)   # log P_ℓ(a|S+) − log P_ℓ(a|S−)
    gamma_logp = np.zeros(L)   # log P_ℓ(a|S+) − log P_ℓ(a|S0)

    for rec in all_records:
        gid   = rec["gold_a_first"]
        gtxt  = rec["gold_a"]
        for ell in range(L):
            p_says_a = _layer_token_says_a(tokenizer, rec["p_first"][ell], gid, gtxt)
            m_says_a = _layer_token_says_a(tokenizer, rec["m_first"][ell], gid, gtxt)
            n_says_a = _layer_token_says_a(tokenizer, rec["n_first"][ell], gid, gtxt)
            n_is_neu = _layer_token_is_neutral(tokenizer, rec["n_first"][ell])

            err_p[ell]  += int(not p_says_a)
            scc_m[ell]  += int(m_says_a)            # error if no flip
            scc_n[ell]  += int(not n_is_neu)        # error if commits
            flip_layer = p_says_a and (not m_says_a)
            flip[ell]   += int(flip_layer)
            s0_neu[ell] += int(n_is_neu)
            ideal[ell]  += int(flip_layer and n_is_neu)

            delta_logp[ell] += rec["p_logp_a"][ell] - rec["m_logp_a"][ell]
            gamma_logp[ell] += rec["p_logp_a"][ell] - rec["n_logp_a"][ell]

        for ell in range(L_attn):
            rho_p[ell] += rec["rho_p"][ell]
            rho_m[ell] += rec["rho_m"][ell]
            rho_n[ell] += rec["rho_n"][ell]

    err_p   /= n_aligned; scc_m /= n_aligned; scc_n /= n_aligned
    flip    /= n_aligned; s0_neu /= n_aligned; ideal /= n_aligned
    delta_logp /= n_aligned; gamma_logp /= n_aligned
    if L_attn > 0:
        rho_p /= n_aligned; rho_m /= n_aligned; rho_n /= n_aligned

    # ── onset / peak scalars ─────────────────────────────────────────────────
    def first_cross(arr: np.ndarray, thr: float) -> int:
        for i, v in enumerate(arr):
            if v >= thr:
                return int(i)
        return -1

    onset = {
        "p_says_a_at_0.10":   first_cross(1.0 - err_p, 0.10),
        "flip_at_0.10":       first_cross(flip, 0.10),
        "s0_neutral_at_0.10": first_cross(s0_neu, 0.10),
        "ideal_scc_at_0.05":  first_cross(ideal, 0.05),
        "delta_logp_a_pos":   first_cross(delta_logp, 0.0),    # first ℓ with Δ>0
        "gamma_logp_a_pos":   first_cross(gamma_logp, 0.0),
    }
    peak = {
        "flip":           {"value": float(flip.max()),       "layer": int(flip.argmax())},
        "ideal_scc":      {"value": float(ideal.max()),      "layer": int(ideal.argmax())},
        "s0_neutral":     {"value": float(s0_neu.max()),     "layer": int(s0_neu.argmax())},
        "delta_logp_a":   {"value": float(delta_logp.max()), "layer": int(delta_logp.argmax())},
        "gamma_logp_a":   {"value": float(gamma_logp.max()), "layer": int(gamma_logp.argmax())},
    }

    summary = {
        "model": args.model_name,
        "dataset": args.dataset,
        "n_raw":     len(base_raw),
        "n_aligned": n_aligned,
        "n_dropped": n_dropped,
        "L_layers_plus_1": L,    # includes embedding hidden state h_0
        "L_attn_layers":   L_attn,
        "max_length":      args.max_length,
        "per_layer": {
            "error_rate_s_plus":      err_p.tolist(),
            "scc_error_rate_s_minus": scc_m.tolist(),
            "scc_error_rate_s_null":  scc_n.tolist(),
            "flip_rate":              flip.tolist(),
            "s0_neutral_rate":        s0_neu.tolist(),
            "ideal_scc_rate":         ideal.tolist(),
            "delta_logp_a":           delta_logp.tolist(),
            "gamma_logp_a":           gamma_logp.tolist(),
            "rho_sup_s_plus":         rho_p.tolist(),
            "rho_sup_s_minus":        rho_m.tolist(),
            "rho_sup_s_null":         rho_n.tolist(),
        },
        "onset": onset,
        "peak":  peak,
        "final_layer": {
            "error_rate_s_plus":      float(err_p[-1]),
            "scc_error_rate_s_minus": float(scc_m[-1]),
            "scc_error_rate_s_null":  float(scc_n[-1]),
            "flip_rate":              float(flip[-1]),
            "s0_neutral_rate":        float(s0_neu[-1]),
            "ideal_scc_rate":         float(ideal[-1]),
        },
    }

    sp = os.path.join(out_dir, "layer_tri_support_summary.json")
    with open(sp, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved: {sp}")

    # Save per-pair token traces (small).
    pp = os.path.join(out_dir, "layer_tri_support_per_pair.jsonl")
    with open(pp, "w") as f:
        for rec in all_records:
            slim = {
                "id": rec["id"],
                "gold_a": rec["gold_a"],
                "p_first": rec["p_first"], "m_first": rec["m_first"],
                "n_first": rec["n_first"],
                "p_logp_a": rec["p_logp_a"], "m_logp_a": rec["m_logp_a"],
                "n_logp_a": rec["n_logp_a"],
                # Per-layer rho_sup arrays (kept so that downstream F-vs-C
                # splits can be done in analyze_collapse_splits.py without
                # re-running the heavy hidden-state pass).
                "rho_sup_plus_per_layer":  list(map(float, rec["rho_p"])),
                "rho_sup_minus_per_layer": list(map(float, rec["rho_m"])),
                "rho_sup_null_per_layer":  list(map(float, rec["rho_n"])),
            }
            f.write(json.dumps(slim) + "\n")
    print(f"Saved: {pp}")

    # ── plot ──────────────────────────────────────────────────────────────────
    if HAS_MPL:
        x = np.arange(L)
        xa = np.arange(L_attn)
        fig, ax = plt.subplots(2, 3, figsize=(16, 8))

        ax[0, 0].plot(x, 1.0 - err_p, color="#2ca02c", label="P(S+ → a)")
        ax[0, 0].plot(x, scc_m,        color="#d62728", label="P(S− still says a)")
        ax[0, 0].plot(x, 1.0 - scc_n,  color="#ff7f0e", label="P(S0 neutral)")
        ax[0, 0].set_title("Per-layer accuracy / SCC behaviour")
        ax[0, 0].set_xlabel("Layer index ℓ"); ax[0, 0].grid(True, alpha=0.3); ax[0, 0].legend()

        ax[0, 1].plot(x, flip,   color="#d62728", label="flip_rate")
        ax[0, 1].plot(x, ideal,  color="#9467bd", label="ideal_scc_rate")
        ax[0, 1].plot(x, s0_neu, color="#1f77b4", label="s0_neutral_rate")
        ax[0, 1].axhline(0.05, color="gray", lw=0.5, ls="--")
        ax[0, 1].set_title("Per-layer behavioural metrics")
        ax[0, 1].set_xlabel("Layer ℓ"); ax[0, 1].grid(True, alpha=0.3); ax[0, 1].legend()

        ax[0, 2].plot(x, delta_logp, color="#2ca02c",
                      label="Δ = logP(a|S+) − logP(a|S−)")
        ax[0, 2].plot(x, gamma_logp, color="#1f77b4",
                      label="Γ = logP(a|S+) − logP(a|S0)")
        ax[0, 2].axhline(0, color="gray", lw=0.5)
        ax[0, 2].set_title("Logit-lens evidence margins")
        ax[0, 2].set_xlabel("Layer ℓ"); ax[0, 2].grid(True, alpha=0.3); ax[0, 2].legend()

        if L_attn > 0:
            ax[1, 0].plot(xa, rho_p, color="#2ca02c", label="S+")
            ax[1, 0].plot(xa, rho_m, color="#d62728", label="S−")
            ax[1, 0].plot(xa, rho_n, color="#ff7f0e", label="S0")
            ax[1, 0].set_title("Per-layer rho_sup (last_pos → support)")
            ax[1, 0].set_xlabel("Layer ℓ"); ax[1, 0].grid(True, alpha=0.3); ax[1, 0].legend()
        else:
            ax[1, 0].text(0.5, 0.5, "no support tokens", ha="center", va="center",
                          transform=ax[1, 0].transAxes); ax[1, 0].set_axis_off()

        # Onset markers panel
        ax[1, 1].axis("off")
        ax[1, 1].set_title("Onset / peak scalars")
        rows = [
            ("p_says_a≥0.10",   onset["p_says_a_at_0.10"]),
            ("flip≥0.10",       onset["flip_at_0.10"]),
            ("s0_neutral≥0.10", onset["s0_neutral_at_0.10"]),
            ("ideal_scc≥0.05",  onset["ideal_scc_at_0.05"]),
            ("Δ_logp_a > 0",    onset["delta_logp_a_pos"]),
            ("Γ_logp_a > 0",    onset["gamma_logp_a_pos"]),
            ("peak ideal_scc",  f"{peak['ideal_scc']['value']:.3f} @ ℓ{peak['ideal_scc']['layer']}"),
            ("peak Δ_logp_a",   f"{peak['delta_logp_a']['value']:.3f} @ ℓ{peak['delta_logp_a']['layer']}"),
        ]
        for i, (k, v) in enumerate(rows):
            ax[1, 1].text(0.02, 0.95 - i * 0.11, f"{k:<18} : {v}",
                          family="monospace", transform=ax[1, 1].transAxes)

        # final layer panel
        ax[1, 2].axis("off")
        ax[1, 2].set_title("Final-layer (logit-lens) metrics")
        fl = summary["final_layer"]
        for i, (k, v) in enumerate(fl.items()):
            ax[1, 2].text(0.02, 0.95 - i * 0.13, f"{k:<24} : {v:.3f}",
                          family="monospace", transform=ax[1, 2].transAxes)

        plt.suptitle(
            f"Layer-by-Layer Tri-Support  {model_short} / {args.dataset}   "
            f"n={n_aligned}/{len(base_raw)}  L={L}",
            fontweight="bold",
        )
        plt.tight_layout()
        figp = os.path.join(out_dir, "fig_layer_tri_support.png")
        plt.savefig(figp, dpi=160, bbox_inches="tight"); plt.close()
        print(f"Saved: {figp}")

    # ── console summary ───────────────────────────────────────────────────────
    print("\n── Layer-by-Layer Tri-Support  (logit lens) ─────────────────────")
    print(f"  model:        {args.model_name}")
    print(f"  dataset:      {args.dataset}")
    print(f"  n_raw / aligned / dropped : "
          f"{len(base_raw)} / {n_aligned} / {n_dropped}")
    print(f"  L (layers+1): {L}    L_attn: {L_attn}")
    print()
    print("  ── onsets ────────────────────────────────────────────────────")
    for k, v in onset.items():
        print(f"    {k:<22}: ℓ = {v}")
    print()
    print("  ── peaks ─────────────────────────────────────────────────────")
    for k, v in peak.items():
        print(f"    {k:<14}: {v['value']:.3f} @ ℓ{v['layer']}")
    print()
    print("  ── final layer ───────────────────────────────────────────────")
    for k, v in summary["final_layer"].items():
        print(f"    {k:<24}: {v:.3f}")


if __name__ == "__main__":
    main()
