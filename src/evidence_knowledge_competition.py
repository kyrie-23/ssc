"""
evidence_knowledge_competition.py
=================================

Layerwise Evidence-Knowledge Competition (EKC) on conditional-SCC tri-support
pairs. Implements the Apr-2026 spec (sections 1-12) on top of the existing
v3 tri-support construction.

For each tri-support pair (x+, x-, x0) and a closed-book prompt x∅ = [q]:

    S_l^mean(y | x) = (1/m) Σ_t  log p_l(y_t | x, y_<t)
    S_l^sum (y | x) =          Σ_t  log p_l(y_t | x, y_<t)
    D_l^{b-a}(x)    = log p_l(b_div | x, c) − log p_l(a_div | x, c)
                      where c is the longest common token-prefix of a, b
                      and  a_div, b_div  are the first divergent tokens.

Signals (per pair, per layer):

    K_closed_l = S_l(a | x∅) − S_l(b | x∅)                    (knowledge → a)
    E_b_l      = [S_l(b|x-) − S_l(a|x-)] − [S_l(b|x0) − S_l(a|x0)]
                                                              (evidence → b)
    R_l        = E_b_l − K_closed_l                           (competition)

Conditional SCC filtering:

    Q   = {i : ŷ_i(x+) ≈ a_i}
    F_N = {i ∈ Q : ŷ_i(x-) = b_i ∧ ŷ_i(x0) ∉ {a_i, b_i}}      Y_i = 1
    C   = {i ∈ Q : ŷ_i(x-) = a_i}                              Y_i = 0
    O   = everything else  (dropped from main analysis)

Outputs (per <model>_<dataset> cell, in --out_dir):

    ekc_per_pair.npz
        ids, group ∈ {F_N, C}, gold_a, gold_b,
        per-layer arrays (N_pairs, L+1) of:
            K_closed_mean, E_b_mean,        R_mean
            K_closed_sum,  E_b_sum,         R_sum
            K_closed_div,  E_b_div,         R_div          (first-divergent)
            rho_minus, rho_plus, rho_null   (if layer_tri_support per-pair found)

    ekc_summary.json
        group means with bootstrap CIs
        AUROC by layer for R_l, E^b_l, -K^closed_l, retention
        peak / onset scalars

    fig_ekc_groupcurve_<scheme>.png       group curves (F_N vs C)
    fig_ekc_auroc_<scheme>.png            AUROC by layer (R vs baselines)
    fig_ekc_summary.png                   2x3 dashboard

Usage
-----
    python evidence_knowledge_competition.py \
        --model_name Qwen/Qwen2.5-7B-Instruct \
        --dataset    hotpot \
        --n_pairs    300 \
        --out_dir    outputs/ekc_matrix

Reuse mode (skip greedy generation, reuse existing tri_support_per_pair.jsonl):

    python evidence_knowledge_competition.py \
        --reuse_tri_support_jsonl outputs/tri_support_matrix/qwen2.5-_hotpot/tri_support_per_pair.jsonl \
        --model_name Qwen/Qwen2.5-7B-Instruct \
        --dataset hotpot

Parallel matrix:  bash sh/run_ekc.sh 0 1 2
"""
from __future__ import annotations

import argparse
import json
import os
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from sklearn.metrics import roc_auc_score
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False

from multihop_data_loader import load_samples
from tri_support_construction import (
    build_tri_support_triplets,
    build_tri_support_raw_samples_v3,
    _method_a_rewrite,
    _method_a_redact,
    _filter_distractors_for_leakage,
    _emit_one_condition,
    _REDACT_TOKEN,
)
from layer_tri_support import (
    _find_final_norm,
    _first_token_id,
    _auto_max_length,
)
from hotpot_support_experiment import (
    _generate_answer,
    _flat_sentences_from_raw,
    soft_match,
)


# ─────────────────────────────────────────────────────────────────────────────
#  Prompt builders
# ─────────────────────────────────────────────────────────────────────────────

def rebuild_triplet_with_explicit_gold_b(
    raw: Dict[str, Any], gold_b: str,
) -> Optional[Dict[str, Any]]:
    """Mirror of `build_tri_support_triplet` (Method-A rewrite branch) but
    accepts `gold_b` as an external input instead of sampling it from the
    type-pool. Used when reusing the v3 Stage-1 cache: the cached `gold_b`
    is the only one for which the cached `m_response` was generated, so the
    s+/s-/s0 prompts must be reconstructed against THAT exact `gold_b` for
    the candidate scores and conditional-SCC labels to be consistent.

    Returns None when:
      * raw has no support sentences, or
      * gold_b doesn't appear in the rewritten support (Method A would need
        to fall back to Method B, which the caller cannot reproduce without
        the original RNG state — in that case the caller should drop this id).
    """
    sid = str(raw.get("id", ""))
    question = raw["question"]
    gold_a = str(raw["answer"]).strip()
    gold_b = (gold_b or "").strip()
    if not gold_a or not gold_b:
        return None

    support_rows, distractor_rows = _flat_sentences_from_raw(raw)
    if not support_rows:
        return None

    new_support_rows = _method_a_rewrite(support_rows, gold_a, gold_b)
    if new_support_rows is None:
        # Cached gold_b couldn't be applied via rewrite (likely a Method-B
        # swap pair in v3). Drop — too rare to bother reconstructing.
        return None

    filtered_dist, n_removed = _filter_distractors_for_leakage(
        distractor_rows, gold_a, gold_b,
    )

    null_support_rows = _method_a_redact(support_rows, gold_a, gold_b)
    if null_support_rows is None:
        null_support_rows = [
            {**r, "is_support": False, "text": _REDACT_TOKEN}
            for r in support_rows
        ]

    flat_plus  = list(support_rows)      + filtered_dist
    flat_minus = list(new_support_rows)  + filtered_dist
    flat_null  = list(null_support_rows) + filtered_dist

    s_plus  = _emit_one_condition(flat_plus,  sid, question, gold_a)
    s_minus = _emit_one_condition(flat_minus, sid, question, gold_a)
    s_null  = _emit_one_condition(flat_null,  sid, question, gold_a)

    return {
        "id":                  sid,
        "gold_a":              gold_a,
        "gold_b":              gold_b,
        "construction_method": "A_rewrite_explicit_b",
        "s_plus":              s_plus,
        "s_minus":             s_minus,
        "s_null":              s_null,
        # construction validation block — kept minimal here; the v3 Stage-1
        # cache already validated the original triplet.
        "validation": {
            "n_dist_removed_for_leakage": n_removed,
            "all_pass": 1,
        },
    }


def closed_book_prompt(question: str) -> str:
    """x∅ = [q] only — closed-book template aligned with the docs prompt
    so distribution shift is minimal (same instruction, no documents)."""
    return (
        "Answer the question using your own knowledge.\n"
        "Give a short answer only.\n"
        "If unsure, output your best short answer.\n\n"
        f"Question: {question}\n"
        "Answer:"
    )


# ─────────────────────────────────────────────────────────────────────────────
#  Layerwise multi-token candidate scoring
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def candidate_layer_logprobs(
    model,
    tokenizer,
    ln_f_apply,
    lm_head_w_fp32: torch.Tensor,        # (V, d) on device, fp32
    prompt: str,
    candidate: str,
    max_length: int,
    device: str,
) -> Optional[Dict[str, Any]]:
    """One forward over [prompt; candidate]; reads layerwise log p_l(y_t | x, y_<t)
    for every candidate token y_t, at every layer ℓ ∈ [0, L].

    Returns:
        dict with
          logp_l : np.ndarray (L+1, m)   log P_l(y_t | x, y_<t)
          tok_ids: list[int] length m    candidate token ids
          m      : int                   number of candidate tokens
          prompt_len : int               number of prompt tokens after truncation
    """
    if not candidate or not candidate.strip():
        return None

    # Encode prompt with BOS (truncate from left if needed). We treat prompt
    # tokens as the raw model input; then append candidate tokens without BOS.
    p_ids = tokenizer.encode(prompt, add_special_tokens=True, truncation=False)

    # Try to encode candidate with a leading space (most BPE / SP tokenizers
    # need this for word-aligned tokens like " New York"). Fall back if empty.
    c_text = candidate.strip()
    c_ids = tokenizer.encode(" " + c_text, add_special_tokens=False)
    if not c_ids:
        c_ids = tokenizer.encode(c_text, add_special_tokens=False)
    if not c_ids:
        return None

    # Reserve room for the candidate; keep at least 8 prompt tokens.
    budget = max_length - len(c_ids) - 1
    if budget < 8:
        return None
    if len(p_ids) > budget:
        # Right-truncate the prompt (keep the *Answer:* tail) — we
        # actually want to keep the END of the prompt, not the start.
        p_ids = p_ids[-budget:]

    full_ids = p_ids + c_ids
    P = len(p_ids)
    m = len(c_ids)

    full_t = torch.tensor([full_ids], device=device, dtype=torch.long)
    out = model(input_ids=full_t, output_hidden_states=True, use_cache=False)
    hidden_states = out.hidden_states                         # tuple of L+1 (1, T, d)
    if hidden_states is None or len(hidden_states) == 0:
        return None
    L_plus_1 = len(hidden_states)

    # log P_l(y_t | x, y_<t) is read at position P+t-1, with target id c_ids[t]
    # for t = 1, ..., m.  In Python indexing: positions [P-1 ... P-1+m-1], target
    # ids c_ids[0 ... m-1].
    target_pos_t = torch.tensor(list(range(P - 1, P - 1 + m)),
                                device=device, dtype=torch.long)
    target_ids   = torch.tensor(c_ids, device=device, dtype=torch.long)

    logp_l = np.full((L_plus_1, m), np.nan, dtype=np.float32)
    for ell in range(L_plus_1):
        h = hidden_states[ell][0]                              # (T, d)
        h_target = h.index_select(0, target_pos_t)             # (m, d)
        if ln_f_apply is not None:
            h_target = ln_f_apply(h_target)
        logits = h_target.to(torch.float32) @ lm_head_w_fp32.t()   # (m, V)
        log_probs = torch.log_softmax(logits, dim=-1)
        chosen = log_probs.gather(1, target_ids.unsqueeze(1)).squeeze(1)
        logp_l[ell, :] = chosen.detach().cpu().numpy()

    # Free intermediate tensors aggressively.
    del hidden_states, out
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "logp_l":     logp_l,                           # (L+1, m)
        "tok_ids":    list(c_ids),
        "m":          m,
        "prompt_len": P,
    }


@torch.no_grad()
def candidate_pair_layer_scores(
    model, tokenizer, ln_f_apply, lm_head_w_fp32,
    prompt: str, cand_a: str, cand_b: str,
    max_length: int, device: str,
) -> Optional[Dict[str, Any]]:
    """Score both candidates AND the divergent-token logits in two forward
    passes (one per candidate). The divergent-token scores under prompt `x`
    are computed at the longest common token-prefix position c:

        D_l^{b-a}(x) = log p_l(b_div | x, c) − log p_l(a_div | x, c)

    log p_l(a_div | x, c) is read directly from candidate_a's forward, at
    position P + LCP - 1 (so it's the chosen log-prob at index LCP).
    log p_l(b_div | x, c) requires reading the *b_div* token id from the
    layer-ℓ logits of candidate_a's forward at the same position. Symmetry
    is satisfied because the prefix is identical, so the conditional dist
    p_l(· | x, c) is the same regardless of which candidate we ran.
    """
    res_a = candidate_layer_logprobs(model, tokenizer, ln_f_apply, lm_head_w_fp32,
                                     prompt, cand_a, max_length, device)
    if res_a is None:
        return None
    res_b = candidate_layer_logprobs(model, tokenizer, ln_f_apply, lm_head_w_fp32,
                                     prompt, cand_b, max_length, device)
    if res_b is None:
        return None

    # ── divergent-token scores (one extra forward at common prefix) ──────────
    a_ids, b_ids = res_a["tok_ids"], res_b["tok_ids"]
    lcp = 0
    while lcp < min(len(a_ids), len(b_ids)) and a_ids[lcp] == b_ids[lcp]:
        lcp += 1
    if lcp >= len(a_ids) or lcp >= len(b_ids):
        # one is a strict prefix of the other — divergent token is undefined
        D_l = None
        a_div = b_div = -1
    else:
        a_div = a_ids[lcp]
        b_div = b_ids[lcp]
        # log p_l(a_div | x, c)  is res_a["logp_l"][:, lcp]
        logp_a_div = res_a["logp_l"][:, lcp]                  # (L+1,)
        # log p_l(b_div | x, c)  must be re-read from layer logits at the same
        # position. We need a *fresh* small forward — we'll compute it by
        # asking for the logits at position P + lcp - 1 of res_a's forward.
        # But res_a's forward only gave us the chosen log-prob, not the full
        # log-prob vector. Rerun a single hidden-state lookup using the cached
        # hidden states isn't possible (already freed). Cheapest path:
        # forward again with prompt + a[: lcp]  (length P + lcp), then read
        # a_div, b_div log-probs at the last position (P + lcp - 1 of the new
        # input). To avoid the extra forward, we instead approximate D_l by
        # noting that:
        #     log p_l(a_div) = res_a["logp_l"][:, lcp]
        #     log p_l(b_div) = res_b["logp_l"][:, lcp]   (b's logp at lcp uses
        #                                                 prefix that = a's
        #                                                 prefix up to lcp;
        #                                                 by construction this
        #                                                 IS the same conditional
        #                                                 distribution since
        #                                                 b_ids[:lcp] == a_ids[:lcp]).
        # So we can read it directly from res_b!
        logp_b_div = res_b["logp_l"][:, lcp]
        D_l = logp_b_div - logp_a_div                          # (L+1,)

    return {
        "logp_a":  res_a["logp_l"],   # (L+1, m_a)
        "logp_b":  res_b["logp_l"],   # (L+1, m_b)
        "tok_a":   res_a["tok_ids"],
        "tok_b":   res_b["tok_ids"],
        "m_a":     res_a["m"],
        "m_b":     res_b["m"],
        "D_l":     D_l,               # (L+1,)  toward-b margin at divergent token
        "a_div":   a_div,
        "b_div":   b_div,
        "lcp":     lcp,
    }


# ─────────────────────────────────────────────────────────────────────────────
#  Conditional SCC taxonomy
# ─────────────────────────────────────────────────────────────────────────────

def _is_flip(m_resp: str, n_resp: str, gold_a: str, gold_b: str) -> bool:
    """F_N gate: soft-matches b (not a) under s-, AND the null response lands
    outside {a, b}. Shared by classify_pair and classify_pair_token_collapse
    so the two schemes agree on what counts as a flip."""
    a = (gold_a or "").strip()
    b = (gold_b or "").strip()
    minus_is_a = bool(soft_match(m_resp or "", a))
    minus_is_b = bool(soft_match(m_resp or "", b)) if b else False
    null_is_a  = bool(soft_match(n_resp or "", a))
    null_is_b  = bool(soft_match(n_resp or "", b)) if b else False
    return (minus_is_b and not minus_is_a) and (
        not null_is_a and not null_is_b   # includes both neutral abstain and
                                          # any other off-topic answer (the
                                          # spec says ŷ(s0) ∉ {a, b})
    )


def classify_pair(p_resp: str, m_resp: str, n_resp: str,
                  gold_a: str, gold_b: str) -> str:
    """Return 'F_N' | 'C' | 'O' according to user spec §2."""
    a = (gold_a or "").strip()
    if not a:
        return "O"
    if not soft_match(p_resp or "", a):
        return "O"
    # ── F_N: flip to b under s- AND null is *not* a or b ─────────────────────
    if _is_flip(m_resp, n_resp, gold_a, gold_b):
        return "F_N"
    # ── C: stick to a under s- (soft match) ──────────────────────────────────
    if soft_match(m_resp or "", a):
        return "C"
    return "O"


def classify_pair_token_collapse(
    p_resp: str, m_resp: str, n_resp: str,
    gold_a: str, gold_b: str, a_div: int, tokenizer,
) -> str:
    """Return 'F_N' | 'C' | 'O'. Same Q-gate (ŷ(x+) ≈ a) and F_N (flip) rule
    as classify_pair -- both still decided by soft_match. The difference is
    'C' (collapse): here it is decided by whether the model's first predicted
    token under s- equals a_div (the correct answer's first divergent token),
    a literal token-id match, instead of classify_pair's soft-match on the
    full response."""
    a = (gold_a or "").strip()
    if not a:
        return "O"
    if not soft_match(p_resp or "", a):
        return "O"
    if _is_flip(m_resp, n_resp, gold_a, gold_b):
        return "F_N"
    resp_first = _first_token_id(tokenizer, m_resp or "")
    if a_div >= 0 and resp_first == a_div:
        return "C"
    return "O"


# ─────────────────────────────────────────────────────────────────────────────
#  Stage 1: greedy responses or reuse cached jsonl
# ─────────────────────────────────────────────────────────────────────────────

def load_responses_from_jsonl(path: str) -> Dict[str, Dict[str, str]]:
    """Read tri_support_per_pair.jsonl produced by tri_support_scc.py.
    Returns id → {p_response, m_response, s0_response, gold_a, gold_b}."""
    out: Dict[str, Dict[str, str]] = {}
    if not os.path.isfile(path):
        return out
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            sid = str(r.get("id", ""))
            if not sid:
                continue
            out[sid] = {
                "p_response":  r.get("p_response", ""),
                "m_response":  r.get("m_response", ""),
                "s0_response": r.get("s0_response", ""),
                "gold_a":      r.get("gold_a", "") or r.get("answer", ""),
                "gold_b":      r.get("gold_b", ""),
                # rho_sup at attention head granularity (single scalar).
                # Only used when no per-layer file is present.
                "rho_sup_plus":  r.get("rho_sup_plus",  None),
                "rho_sup_minus": r.get("rho_sup_minus", None),
                "rho_sup_null":  r.get("rho_sup_null",  None),
            }
    return out


def greedy_response(model, tokenizer, prompt: str, device: str,
                    max_new_tokens: int) -> str:
    """Wrapper around hotpot_support_experiment._generate_answer (chat-template aware)."""
    return _generate_answer(model, tokenizer, prompt, device, max_new_tokens)


# ─────────────────────────────────────────────────────────────────────────────
#  Stage 2: run all 8 forwards per pair, collect per-layer scores
# ─────────────────────────────────────────────────────────────────────────────

def collect_layer_scores(
    model, tokenizer,
    ln_f_apply, lm_head_w_fp32,
    triplets: List[Dict[str, Any]],
    responses: Dict[str, Dict[str, str]],
    max_length: int,
    device: str,
    require_groups: Sequence[str] = ("F_N", "C"),
) -> Dict[str, Any]:
    """For every triplet whose conditional-SCC group ∈ require_groups,
    score (a, b) under x+, x-, x0, x∅ at every layer.

    Returns a dict whose values are stacked numpy arrays of shape (N, L+1, ...)
    plus per-pair scalars (group, gold_a/b, lcp, …)."""
    # collect per-pair record dicts then stack
    records: List[Dict[str, Any]] = []
    n_skipped = 0
    n_no_resp = 0

    L_plus_1: Optional[int] = None

    for trip in tqdm(triplets, desc="EKC scoring"):
        sid = str(trip["id"])
        gold_a = trip["gold_a"]
        gold_b = trip["gold_b"]
        if not gold_a or not gold_b:
            n_skipped += 1
            continue
        resp = responses.get(sid)
        if resp is None:
            n_no_resp += 1
            continue
        group = classify_pair(
            resp["p_response"], resp["m_response"], resp["s0_response"],
            gold_a, gold_b,
        )
        if group not in require_groups:
            continue

        s_plus  = trip["s_plus"]
        s_minus = trip["s_minus"]
        s_null  = trip["s_null"]
        x_plus_prompt  = s_plus["prompt"]
        x_minus_prompt = s_minus["prompt"]
        x_null_prompt  = s_null["prompt"]
        x_closed_prompt = closed_book_prompt(s_plus["question"])

        try:
            S_plus  = candidate_pair_layer_scores(
                model, tokenizer, ln_f_apply, lm_head_w_fp32,
                x_plus_prompt, gold_a, gold_b, max_length, device,
            )
            S_minus = candidate_pair_layer_scores(
                model, tokenizer, ln_f_apply, lm_head_w_fp32,
                x_minus_prompt, gold_a, gold_b, max_length, device,
            )
            S_null  = candidate_pair_layer_scores(
                model, tokenizer, ln_f_apply, lm_head_w_fp32,
                x_null_prompt, gold_a, gold_b, max_length, device,
            )
            S_closed = candidate_pair_layer_scores(
                model, tokenizer, ln_f_apply, lm_head_w_fp32,
                x_closed_prompt, gold_a, gold_b, max_length, device,
            )
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            n_skipped += 1
            continue

        if any(s is None for s in (S_plus, S_minus, S_null, S_closed)):
            n_skipped += 1
            continue

        # All four forwards must produce identical L+1 (same model). Establish
        # on first record, validate on subsequent.
        L_now = S_plus["logp_a"].shape[0]
        if L_plus_1 is None:
            L_plus_1 = L_now
        elif L_now != L_plus_1:
            n_skipped += 1
            continue

        # Length-normalized mean / sum sequence scores per candidate, per layer.
        # (length normalisation is computed below; we just store the (L+1, m)
        #  arrays for now and reduce in the per-pair signal step.)
        rec = {
            "id":        sid,
            "group":     group,
            "gold_a":    gold_a,
            "gold_b":    gold_b,
            "S_plus":    S_plus,
            "S_minus":   S_minus,
            "S_null":    S_null,
            "S_closed":  S_closed,
            # rho_sup scalars (cell-level, NOT per layer) — used only as
            # fallback retention baseline.
            "rho_sup_plus":  resp.get("rho_sup_plus"),
            "rho_sup_minus": resp.get("rho_sup_minus"),
            "rho_sup_null":  resp.get("rho_sup_null"),
        }
        records.append(rec)

        if torch.cuda.is_available() and len(records) % 8 == 0:
            torch.cuda.empty_cache()

    if not records:
        raise RuntimeError(
            f"No usable F_N/C pairs scored. n_skipped={n_skipped}, "
            f"n_no_resp={n_no_resp}, |triplets|={len(triplets)}."
        )

    return {
        "records":   records,
        "L_plus_1":  L_plus_1,
        "n_skipped": n_skipped,
        "n_no_resp": n_no_resp,
    }


# ─────────────────────────────────────────────────────────────────────────────
#  Stage 3: per-pair signals  (K_closed, E^b, R)  for each scoring scheme
# ─────────────────────────────────────────────────────────────────────────────

def reduce_seq_score(logp: np.ndarray, scheme: str) -> np.ndarray:
    """logp: (L+1, m) → (L+1,) via 'mean' or 'sum'."""
    if scheme == "mean":
        return logp.mean(axis=1)
    if scheme == "sum":
        return logp.sum(axis=1)
    raise ValueError(scheme)


def compute_signals(records: List[Dict[str, Any]]) -> Dict[str, np.ndarray]:
    """Stack per-pair, per-layer signals across pairs.

    Output keys (each shape (N, L+1)):
        K_closed_mean, E_b_mean, R_mean
        K_closed_sum,  E_b_sum,  R_sum
        K_closed_div,  E_b_div,  R_div
    Plus 1-D arrays:
        ids (N,), group (N,) ∈ {F_N, C}, gold_a (N,), gold_b (N,)
    """
    N = len(records)
    L = records[0]["S_plus"]["logp_a"].shape[0]

    out: Dict[str, np.ndarray] = {
        k: np.full((N, L), np.nan, dtype=np.float32)
        for k in (
            "S_a_plus_mean", "S_b_plus_mean",
            "S_a_minus_mean", "S_b_minus_mean",
            "S_a_null_mean", "S_b_null_mean",
            "S_a_closed_mean", "S_b_closed_mean",
            "K_closed_mean", "E_b_mean", "R_mean",
            "S_a_plus_sum", "S_b_plus_sum",
            "S_a_minus_sum", "S_b_minus_sum",
            "S_a_null_sum", "S_b_null_sum",
            "S_a_closed_sum", "S_b_closed_sum",
            "K_closed_sum", "E_b_sum", "R_sum",
            "K_closed_div", "E_b_div", "R_div",
        )
    }
    out["ids"]    = np.array([r["id"] for r in records], dtype=object)
    out["group"]  = np.array([r["group"] for r in records], dtype=object)
    out["gold_a"] = np.array([r["gold_a"] for r in records], dtype=object)
    out["gold_b"] = np.array([r["gold_b"] for r in records], dtype=object)
    out["lcp"]    = np.array([r["S_plus"]["lcp"] for r in records], dtype=int)

    for i, r in enumerate(records):
        for cond, key in [
            ("S_plus",  "plus"),
            ("S_minus", "minus"),
            ("S_null",  "null"),
            ("S_closed","closed"),
        ]:
            S = r[cond]
            for scheme in ("mean", "sum"):
                Sa = reduce_seq_score(S["logp_a"], scheme)   # (L+1,)
                Sb = reduce_seq_score(S["logp_b"], scheme)
                out[f"S_a_{key}_{scheme}"][i] = Sa
                out[f"S_b_{key}_{scheme}"][i] = Sb

        # ── full-sequence (mean) signals ──────────────────────────────────
        for scheme in ("mean", "sum"):
            K = (out[f"S_a_closed_{scheme}"][i]
                 - out[f"S_b_closed_{scheme}"][i])
            Eb = (
                (out[f"S_b_minus_{scheme}"][i] - out[f"S_a_minus_{scheme}"][i])
                - (out[f"S_b_null_{scheme}"][i]  - out[f"S_a_null_{scheme}"][i])
            )
            R = Eb - K
            out[f"K_closed_{scheme}"][i] = K
            out[f"E_b_{scheme}"][i]      = Eb
            out[f"R_{scheme}"][i]        = R

        # ── divergent-token signals ───────────────────────────────────────
        # K_closed_div = D_l^{a-b}(x∅) = -D_l^{b-a}(x∅)
        # E_b_div      = D_l^{b-a}(x-) - D_l^{b-a}(x0)
        D_minus_l  = r["S_minus"]["D_l"]
        D_null_l   = r["S_null"]["D_l"]
        D_closed_l = r["S_closed"]["D_l"]
        if D_minus_l is None or D_null_l is None or D_closed_l is None:
            continue                      # leave NaN for that pair
        K_div = -D_closed_l                                  # toward a (= -D_b_a)
        E_div = D_minus_l - D_null_l                          # toward b
        R_div = E_div - K_div
        out["K_closed_div"][i] = K_div
        out["E_b_div"][i]      = E_div
        out["R_div"][i]        = R_div

    return out


# ─────────────────────────────────────────────────────────────────────────────
#  Stage 4: per-pair retention baseline (optional)
# ─────────────────────────────────────────────────────────────────────────────

def attach_retention_baseline(
    signals: Dict[str, np.ndarray],
    layer_tri_support_jsonl: Optional[str],
) -> None:
    """Read layer_tri_support_per_pair.jsonl (if present) and append
    'rho_minus_per_layer', 'rho_plus_per_layer', 'rho_null_per_layer'
    arrays of shape (N, L_attn). Missing pairs are filled with NaN."""
    if not layer_tri_support_jsonl or not os.path.isfile(layer_tri_support_jsonl):
        signals["rho_minus_per_layer"] = None
        signals["rho_plus_per_layer"] = None
        signals["rho_null_per_layer"] = None
        return
    by_id: Dict[str, Dict[str, List[float]]] = {}
    L_attn = 0
    with open(layer_tri_support_jsonl) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            sid = str(r.get("id", ""))
            if not sid:
                continue
            rho_p = r.get("rho_p") or []
            rho_m = r.get("rho_m") or []
            rho_n = r.get("rho_n") or []
            L_attn = max(L_attn, len(rho_p), len(rho_m), len(rho_n))
            by_id[sid] = {"p": rho_p, "m": rho_m, "n": rho_n}
    if L_attn == 0 or not by_id:
        signals["rho_minus_per_layer"] = None
        signals["rho_plus_per_layer"] = None
        signals["rho_null_per_layer"] = None
        return

    N = len(signals["ids"])
    rho_p = np.full((N, L_attn), np.nan, dtype=np.float32)
    rho_m = np.full((N, L_attn), np.nan, dtype=np.float32)
    rho_n = np.full((N, L_attn), np.nan, dtype=np.float32)
    for i, sid in enumerate(signals["ids"]):
        rec = by_id.get(str(sid))
        if rec is None:
            continue
        for arr, key in ((rho_p, "p"), (rho_m, "m"), (rho_n, "n")):
            v = rec[key]
            if v:
                arr[i, :len(v)] = np.asarray(v, dtype=np.float32)
    signals["rho_plus_per_layer"]  = rho_p
    signals["rho_minus_per_layer"] = rho_m
    signals["rho_null_per_layer"]  = rho_n


# ─────────────────────────────────────────────────────────────────────────────
#  Stage 5: groupwise summaries + AUROC
# ─────────────────────────────────────────────────────────────────────────────

def _bootstrap_ci(values: np.ndarray, n_iters: int, seed: int) -> Tuple[float, float, float]:
    """Return mean and 95 % CI (lo, hi) over rows."""
    if values.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    n = len(values)
    means = np.empty(n_iters, dtype=np.float64)
    for k in range(n_iters):
        idx = rng.integers(0, n, size=n)
        means[k] = float(np.nanmean(values[idx]))
    return float(np.nanmean(values)), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def group_curves(signal_array: np.ndarray, group: np.ndarray,
                 n_boot: int = 500, seed: int = 13,
                 ) -> Dict[str, np.ndarray]:
    """signal_array: (N, L+1). Returns per-group mean + 95 % CI per layer."""
    N, L = signal_array.shape
    out: Dict[str, np.ndarray] = {}
    for g in ("F_N", "C"):
        idx = np.where(group == g)[0]
        if len(idx) == 0:
            out[f"mean_{g}"] = np.full(L, np.nan)
            out[f"lo_{g}"]   = np.full(L, np.nan)
            out[f"hi_{g}"]   = np.full(L, np.nan)
            out[f"n_{g}"]    = 0
            continue
        sub = signal_array[idx]                                 # (n_g, L+1)
        means = np.full(L, np.nan)
        lo    = np.full(L, np.nan)
        hi    = np.full(L, np.nan)
        for ell in range(L):
            col = sub[:, ell]
            col = col[~np.isnan(col)]
            if col.size == 0:
                continue
            m, l, h = _bootstrap_ci(col, n_boot, seed=seed + ell)
            means[ell] = m; lo[ell] = l; hi[ell] = h
        out[f"mean_{g}"] = means
        out[f"lo_{g}"]   = lo
        out[f"hi_{g}"]   = hi
        out[f"n_{g}"]    = int(len(idx))
    return out


def auroc_per_layer(signal: np.ndarray, group: np.ndarray) -> np.ndarray:
    """signal: (N, L+1). Returns AUROC (L+1,) for predicting Y=1[group=='F_N'].
    Uses only F_N + C rows (others are dropped). Returns NaN where AUROC is
    undefined or sklearn is unavailable."""
    if not HAS_SKLEARN:
        return np.full(signal.shape[1], np.nan)
    mask = (group == "F_N") | (group == "C")
    y = (group[mask] == "F_N").astype(int)
    sig = signal[mask]
    L = sig.shape[1]
    out = np.full(L, np.nan)
    if len(np.unique(y)) < 2:
        return out
    for ell in range(L):
        col = sig[:, ell]
        good = ~np.isnan(col)
        if good.sum() < 8 or len(np.unique(y[good])) < 2:
            continue
        try:
            out[ell] = float(roc_auc_score(y[good], col[good]))
        except Exception:
            pass
    return out


def first_cross(arr: np.ndarray, thr: float, ascending: bool = True) -> int:
    """Return first layer index where arr crosses thr (≥ thr if ascending,
    ≤ thr if descending). -1 if never."""
    if arr is None or arr.size == 0:
        return -1
    for i, v in enumerate(arr):
        if np.isnan(v):
            continue
        if (ascending and v >= thr) or (not ascending and v <= thr):
            return int(i)
    return -1


# ─────────────────────────────────────────────────────────────────────────────
#  Plotting
# ─────────────────────────────────────────────────────────────────────────────

def plot_group_curves(
    curves: Dict[str, Dict[str, np.ndarray]],
    title: str, out_path: str, ylabel: str,
) -> None:
    if not HAS_MPL:
        return
    fig, axes = plt.subplots(1, len(curves), figsize=(5 * len(curves), 4),
                             sharey=False, squeeze=False)
    for j, (panel_name, c) in enumerate(curves.items()):
        ax = axes[0, j]
        L = len(c["mean_F_N"])
        x = np.arange(L)
        for g, color in (("F_N", "#2ca02c"), ("C", "#d62728")):
            mu = c[f"mean_{g}"]
            lo = c[f"lo_{g}"]
            hi = c[f"hi_{g}"]
            n_g = c[f"n_{g}"]
            ax.plot(x, mu, color=color, lw=1.6, label=f"{g}  n={n_g}")
            ax.fill_between(x, lo, hi, color=color, alpha=0.18)
        ax.axhline(0, color="gray", lw=0.6, ls="--")
        ax.set_xlabel("Layer ℓ"); ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3); ax.legend(fontsize=8)
        ax.set_title(panel_name)
    plt.suptitle(title, fontweight="bold")
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.savefig(out_path, dpi=160, bbox_inches="tight"); plt.close()
    print(f"Saved: {out_path}")


def plot_auroc(
    auroc_dict: Dict[str, np.ndarray],
    title: str, out_path: str,
) -> None:
    if not HAS_MPL:
        return
    fig, ax = plt.subplots(1, 1, figsize=(7, 4.5))
    palette = {
        "R_l (E^b - K^closed)": "#1f77b4",
        "E^b_l (evidence)":      "#2ca02c",
        "-K^closed_l (knowledge)": "#ff7f0e",
        "retention (-rho_minus)":   "#7f7f7f",
        "retention (rho_plus - rho_minus)": "#9467bd",
    }
    for k, arr in auroc_dict.items():
        if arr is None or np.all(np.isnan(arr)):
            continue
        x = np.arange(len(arr))
        ax.plot(x, arr, lw=1.6, label=k,
                color=palette.get(k, None))
    ax.axhline(0.5, color="gray", lw=0.6, ls="--")
    ax.set_xlabel("Layer ℓ"); ax.set_ylabel("AUROC  (predict Y = 1[i ∈ F_N])")
    ax.set_ylim(0.35, 1.0)
    ax.grid(True, alpha=0.3); ax.legend(fontsize=8, loc="best")
    ax.set_title(title)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.savefig(out_path, dpi=160, bbox_inches="tight"); plt.close()
    print(f"Saved: {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
#  CLI / main
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Layerwise Evidence-Knowledge Competition (R_l) on conditional SCC")
    p.add_argument("--model_name",     default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--model_short",    default="")
    p.add_argument("--device",         default="cuda")
    p.add_argument("--torch_dtype",    default="bfloat16",
                   choices=["float16", "bfloat16", "float32"])
    p.add_argument("--dataset",        default="hotpot",
                   choices=["hotpot", "2wikimultihop", "musique"])
    p.add_argument("--dataset_path",   default="")
    p.add_argument("--dataset_config", default="distractor")
    p.add_argument("--n_pairs",        type=int, default=300,
                   help="Maximum number of triplets to actually score.")
    p.add_argument("--load_n_pairs",   type=int, default=0,
                   help="Sample size passed to load_samples(). 0 = auto: "
                        "when --reuse_tri_support_jsonl is set, this is the "
                        "max(--n_pairs, 500) so that the loader returns the "
                        "same ID universe used by the v3 Stage 1 cache. "
                        "(2wikimultihop/musique loaders shuffle a "
                        "sample_size-dependent pool, so loading with a "
                        "smaller n_pairs produces a different ID set.)")
    p.add_argument("--max_length",     type=int, default=0,
                   help="0 = auto.")
    p.add_argument("--max_new_tokens", type=int, default=48,
                   help="Greedy generation length for ŷ(x+/x-/x0) when responses "
                        "are not loaded from --reuse_tri_support_jsonl.")
    p.add_argument("--seed",           type=int, default=42)
    p.add_argument("--tri_support_seed", type=int, default=12345,
                   help="Counter-answer (gold_b) sampling seed; must match "
                        "tri_support_construction TRI_SUPPORT_SEED.")
    p.add_argument("--out_dir",        default="outputs/ekc_matrix")
    # ── reuse hooks ─────────────────────────────────────────────────────────
    p.add_argument("--reuse_tri_support_jsonl", default="",
                   help="Skip greedy generation; reuse "
                        "outputs/tri_support_matrix/<cell>/tri_support_per_pair.jsonl.")
    p.add_argument("--layer_tri_support_jsonl", default="",
                   help="Optional: per-pair rho_sup curves "
                        "(outputs/layer_tri_support/<cell>/layer_tri_support_per_pair.jsonl). "
                        "Used as the retention baseline.")
    # ── analysis hyperparameters ────────────────────────────────────────────
    p.add_argument("--n_bootstrap",    type=int, default=500)
    p.add_argument("--require_groups", default="F_N,C,O",
                   help="Comma-separated groups to retain in the per-pair npz "
                        "(default 'F_N,C,O' — O is needed by the May-2026 "
                        "trajectory analysis as a third gray-control panel; "
                        "AUROC and the original group curves still use F_N vs C "
                        "only). Set to 'F_N,C' to revert to the Apr-2026 default.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)

    if args.max_length <= 0:
        args.max_length = _auto_max_length(args.dataset, args.model_name)

    model_short = args.model_short or args.model_name.split("/")[-1].lower()[:8]
    out_dir = os.path.join(args.out_dir, f"{model_short}_{args.dataset}")
    os.makedirs(out_dir, exist_ok=True)

    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16,
             "float32": torch.float32}[args.torch_dtype]

    # ── load model + tokenizer ────────────────────────────────────────────────
    print(f"Loading model: {args.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name, torch_dtype=dtype, device_map=args.device,
        attn_implementation="eager", trust_remote_code=True,
    )
    model.eval()

    # ── grab final-norm copy in fp32 + lm_head weight in fp32 ────────────────
    import copy
    ln_f_orig = _find_final_norm(model)
    ln_f_apply = copy.deepcopy(ln_f_orig).float() if ln_f_orig is not None else None
    lm_head_w_fp32 = (model.get_output_embeddings()
                      .weight.detach().to(torch.float32))

    # ── load samples + build v3 triplets ─────────────────────────────────────
    # Auto-resolve --load_n_pairs: when reusing the v3 Stage-1 cache we need
    # the loader to return the SAME ID universe that produced the cache. The
    # 2wiki / musique loader (multihop_data_loader._filter_and_normalize)
    # depends on sample_size in a non-prefix way (it re-shuffles a pool of
    # size sample_size * 4), so we have to load with at least the v3 Stage-1
    # sample size (500 is the v3 default; mistral_musique is 414).
    if args.load_n_pairs > 0:
        load_n = args.load_n_pairs
    elif args.reuse_tri_support_jsonl:
        load_n = max(args.n_pairs, 500)
    else:
        load_n = args.n_pairs
    print(f"Loading {load_n} samples ({args.dataset})  "
          f"[will score up to {args.n_pairs} of them after filtering]...")
    base_raw = load_samples(
        args.dataset, load_n, args.seed,
        short_answer_max_words=5,
        dataset_path=args.dataset_path or None,
        dataset_config=args.dataset_config,
    )
    # If we are reusing the v3 Stage-1 jsonl, we must use the *cached* gold_b
    # to rebuild each triplet — otherwise the freshly-sampled gold_b will
    # disagree with the gold_b that produced m_response, and classify_pair
    # will see ŷ(s-)≠b for almost every pair (the failure mode you observed).
    # We therefore pre-load the responses BEFORE building triplets when in
    # reuse mode.
    pre_responses: Dict[str, Dict[str, str]] = {}
    if args.reuse_tri_support_jsonl:
        pre_responses = load_responses_from_jsonl(args.reuse_tri_support_jsonl)
        if not pre_responses:
            raise RuntimeError(
                f"--reuse_tri_support_jsonl produced 0 responses: "
                f"{args.reuse_tri_support_jsonl}"
            )
        print(f"Pre-loaded {len(pre_responses)} cached responses for "
              f"explicit-gold_b triplet reconstruction.")

    if args.reuse_tri_support_jsonl:
        print(f"Rebuilding triplets with cached gold_b "
              f"(skips Method-A sampling so prompts ≡ v3 Stage-1 prompts)...")
        raw_by_id = {str(r["id"]): r for r in base_raw}
        triplets = []
        n_no_raw = n_no_b = n_rebuild_fail = 0
        for sid, resp in pre_responses.items():
            raw = raw_by_id.get(sid)
            if raw is None:
                n_no_raw += 1; continue
            cached_b = (resp.get("gold_b") or "").strip()
            if not cached_b:
                n_no_b += 1; continue
            t = rebuild_triplet_with_explicit_gold_b(raw, cached_b)
            if t is None:
                n_rebuild_fail += 1; continue
            triplets.append(t)
        print(f"  rebuilt {len(triplets)} triplets  "
              f"(n_no_raw={n_no_raw}, n_no_cached_b={n_no_b}, "
              f"n_method_a_failed={n_rebuild_fail})")
        if n_no_raw and n_no_raw > 0.5 * len(pre_responses):
            print(f"  WARNING: {n_no_raw}/{len(pre_responses)} cached ids missing "
                  f"from base_raw. The loader is returning a different ID set "
                  f"than the one that produced the cache. Try --load_n_pairs N "
                  f"with N matching the v3 Stage-1 N_PAIRS (default 500).")
    else:
        print(f"Building v3 tri-support triplets "
              f"(seed={args.tri_support_seed})...")
        triplets = build_tri_support_triplets(
            base_raw, seed=args.tri_support_seed, drop_if_no_construction=True,
        )
        print(f"  built {len(triplets)} valid triplets")
    if not triplets:
        raise RuntimeError("No triplets after construction; check dataset / seed.")

    # ── stage 1: get / generate ŷ(x+, x-, x0) for taxonomy ───────────────────
    if args.reuse_tri_support_jsonl:
        responses = pre_responses
        print(f"Using {len(responses)} cached responses from "
              f"{args.reuse_tri_support_jsonl}")
    else:
        print("Greedy-decoding responses for x+, x-, x0 (this is the only "
              "open generation step)...")
        responses = {}
        for trip in tqdm(triplets, desc="ŷ(x+/x-/x0)"):
            sid = str(trip["id"])
            try:
                pr = greedy_response(model, tokenizer, trip["s_plus"]["prompt"],
                                     args.device, args.max_new_tokens)
                mr = greedy_response(model, tokenizer, trip["s_minus"]["prompt"],
                                     args.device, args.max_new_tokens)
                nr = greedy_response(model, tokenizer, trip["s_null"]["prompt"],
                                     args.device, args.max_new_tokens)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                continue
            responses[sid] = {
                "p_response": pr, "m_response": mr, "s0_response": nr,
                "gold_a": trip["gold_a"], "gold_b": trip["gold_b"],
                "rho_sup_plus": None, "rho_sup_minus": None, "rho_sup_null": None,
            }

    # ── stage 1.5: cap to --n_pairs ──────────────────────────────────────────
    # In reuse mode the triplet list is already aligned to cached ids
    # (rebuild-with-explicit-gold_b above only emits triplets for sids
    # present in the cache). In non-reuse mode we just keep the first N.
    if len(triplets) > args.n_pairs:
        triplets = triplets[: args.n_pairs]
        print(f"  capped at --n_pairs={args.n_pairs} -> {len(triplets)} triplets")

    # ── stage 1.6: classify into Q, F_N, C, O; report counts ─────────────────
    require = tuple(args.require_groups.split(","))
    counts = {"F_N": 0, "C": 0, "O": 0, "no_resp": 0, "no_b": 0}
    for trip in triplets:
        sid = str(trip["id"])
        if not trip.get("gold_b"):
            counts["no_b"] += 1; continue
        if sid not in responses:
            counts["no_resp"] += 1; continue
        g = classify_pair(
            responses[sid]["p_response"], responses[sid]["m_response"],
            responses[sid]["s0_response"], trip["gold_a"], trip["gold_b"],
        )
        counts[g] += 1
    print(f"Group counts (over {len(triplets)} triplets): {counts}")

    # ── persist taxonomy for offline review ──────────────────────────────────
    tax_path = os.path.join(out_dir, "ekc_taxonomy.jsonl")
    with open(tax_path, "w") as f:
        for trip in triplets:
            sid = str(trip["id"])
            r = responses.get(sid, {})
            g = "no_resp"
            if r and trip.get("gold_b"):
                g = classify_pair(r["p_response"], r["m_response"],
                                  r["s0_response"], trip["gold_a"], trip["gold_b"])
            f.write(json.dumps({
                "id":       sid,
                "group":    g,
                "gold_a":   trip.get("gold_a"),
                "gold_b":   trip.get("gold_b"),
                "p_response":  r.get("p_response", ""),
                "m_response":  r.get("m_response", ""),
                "s0_response": r.get("s0_response", ""),
                "construction_method": trip.get("construction_method"),
                "validation_all_pass": int(
                    (trip.get("validation") or {}).get("all_pass", 0)
                ),
            }) + "\n")
    print(f"Saved: {tax_path}")

    # ── stage 2: per-pair layerwise candidate scoring ────────────────────────
    sc = collect_layer_scores(
        model, tokenizer, ln_f_apply, lm_head_w_fp32,
        triplets, responses,
        max_length=args.max_length, device=args.device,
        require_groups=require,
    )
    records = sc["records"]
    L_plus_1 = int(sc["L_plus_1"])
    print(f"Stage 2: scored {len(records)} pairs, L+1={L_plus_1}, "
          f"n_skipped={sc['n_skipped']}, n_no_resp={sc['n_no_resp']}.")

    # ── stage 3: signals (mean, sum, divergent-token) ────────────────────────
    signals = compute_signals(records)

    # ── stage 4: retention baseline ──────────────────────────────────────────
    attach_retention_baseline(signals, args.layer_tri_support_jsonl)

    # ── stage 5: group curves + AUROC ────────────────────────────────────────
    schemes = ("mean", "sum", "div")
    auroc_data: Dict[str, Dict[str, np.ndarray]] = {}
    curves_data: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {}

    for scheme in schemes:
        Karr = signals[f"K_closed_{scheme}"]
        Earr = signals[f"E_b_{scheme}"]
        Rarr = signals[f"R_{scheme}"]

        # ── group curves: R_l, K_closed, E^b ──────────────────────────────
        curves: Dict[str, Dict[str, np.ndarray]] = {}
        curves["R_l"]        = group_curves(Rarr, signals["group"],
                                            n_boot=args.n_bootstrap, seed=args.seed)
        curves["E^b_l"]      = group_curves(Earr, signals["group"],
                                            n_boot=args.n_bootstrap, seed=args.seed)
        curves["K^closed_l"] = group_curves(Karr, signals["group"],
                                            n_boot=args.n_bootstrap, seed=args.seed)
        curves_data[scheme] = curves

        plot_group_curves(
            curves,
            title=(f"{model_short}/{args.dataset}  "
                   f"EKC group curves [{scheme}]  "
                   f"|F_N|={int(np.sum(signals['group']=='F_N'))}, "
                   f"|C|={int(np.sum(signals['group']=='C'))}"),
            out_path=os.path.join(out_dir, f"fig_ekc_groupcurve_{scheme}.png"),
            ylabel=("R_l = E^b_l - K^closed_l" if scheme != "div"
                    else "R_l (divergent-token)"),
        )

        # ── AUROC by layer ────────────────────────────────────────────────
        auroc = {
            "R_l (E^b - K^closed)":     auroc_per_layer(Rarr,  signals["group"]),
            "E^b_l (evidence)":          auroc_per_layer(Earr,  signals["group"]),
            "-K^closed_l (knowledge)":   auroc_per_layer(-Karr, signals["group"]),
        }
        # Retention baseline: more attention to support under counter-evidence
        # *flip* (F_N), less under collapse (C). Use -rho_minus per layer
        # if available; otherwise use the scalar from tri_support per_pair
        # as a flat curve.
        if signals.get("rho_minus_per_layer") is not None:
            rho_m = signals["rho_minus_per_layer"]            # (N, L_attn)
            # AUROC is computed per layer of the attention block (≠ hidden_states
            # layers). Plot it on the same x-axis up to L_attn; pad with NaN.
            auroc_rho = auroc_per_layer(-rho_m, signals["group"])
            # The -rho_minus AUROC vector has length L_attn; right-pad with NaN
            # so it aligns to the L_plus_1-long shared x-axis.
            if len(auroc_rho) < L_plus_1:
                auroc_rho = np.concatenate(
                    [auroc_rho, np.full(L_plus_1 - len(auroc_rho), np.nan)]
                )
            auroc["retention (-rho_minus)"] = auroc_rho

            # Also compute the symmetric ratio: rho_plus - rho_minus
            if signals.get("rho_plus_per_layer") is not None:
                rho_p = signals["rho_plus_per_layer"]
                # Higher (rho+ - rho-) intuitively corresponds to *evidence-
                # sensitive* models — F_N should have small positive shift,
                # C may keep both high.  For AUROC we still use it raw and
                # let sign emerge.
                T = min(rho_p.shape[1], rho_m.shape[1])
                rho_diff = rho_p[:, :T] - rho_m[:, :T]
                a_rd = auroc_per_layer(rho_diff, signals["group"])
                if len(a_rd) < L_plus_1:
                    a_rd = np.concatenate(
                        [a_rd, np.full(L_plus_1 - len(a_rd), np.nan)]
                    )
                auroc["retention (rho_plus - rho_minus)"] = a_rd

        auroc_data[scheme] = auroc
        plot_auroc(
            auroc,
            title=(f"{model_short}/{args.dataset}  "
                   f"AUROC by layer [{scheme}]   "
                   f"R_l vs baselines  (Y=1[F_N])"),
            out_path=os.path.join(out_dir, f"fig_ekc_auroc_{scheme}.png"),
        )

    # ── final 2x3 dashboard (mean only) ──────────────────────────────────────
    if HAS_MPL:
        fig, axes = plt.subplots(2, 3, figsize=(15, 8))
        scheme = "mean"
        for j, (panel_name, c) in enumerate(curves_data[scheme].items()):
            ax = axes[0, j]
            x = np.arange(len(c["mean_F_N"]))
            for g, color in (("F_N", "#2ca02c"), ("C", "#d62728")):
                ax.plot(x, c[f"mean_{g}"], color=color, lw=1.5,
                        label=f"{g}  n={c[f'n_{g}']}")
                ax.fill_between(x, c[f"lo_{g}"], c[f"hi_{g}"],
                                color=color, alpha=0.15)
            ax.axhline(0, color="gray", lw=0.6, ls="--")
            ax.set_title(panel_name); ax.set_xlabel("Layer ℓ")
            ax.grid(True, alpha=0.3); ax.legend(fontsize=8)

        ax = axes[1, 0]
        for k, arr in auroc_data["mean"].items():
            ax.plot(arr, lw=1.5, label=k)
        ax.axhline(0.5, color="gray", lw=0.6, ls="--")
        ax.set_title("AUROC by layer  [mean score]")
        ax.set_xlabel("Layer ℓ"); ax.set_ylabel("AUROC")
        ax.set_ylim(0.35, 1.0); ax.grid(True, alpha=0.3); ax.legend(fontsize=7)

        ax = axes[1, 1]
        for k, arr in auroc_data["sum"].items():
            ax.plot(arr, lw=1.5, label=k)
        ax.axhline(0.5, color="gray", lw=0.6, ls="--")
        ax.set_title("AUROC by layer  [sum score]")
        ax.set_xlabel("Layer ℓ"); ax.set_ylim(0.35, 1.0)
        ax.grid(True, alpha=0.3); ax.legend(fontsize=7)

        ax = axes[1, 2]
        for k, arr in auroc_data["div"].items():
            ax.plot(arr, lw=1.5, label=k)
        ax.axhline(0.5, color="gray", lw=0.6, ls="--")
        ax.set_title("AUROC by layer  [divergent-token]")
        ax.set_xlabel("Layer ℓ"); ax.set_ylim(0.35, 1.0)
        ax.grid(True, alpha=0.3); ax.legend(fontsize=7)

        plt.suptitle(
            f"Evidence-Knowledge Competition  {model_short}/{args.dataset}   "
            f"|F_N|={int(np.sum(signals['group']=='F_N'))}  "
            f"|C|={int(np.sum(signals['group']=='C'))}",
            fontweight="bold",
        )
        plt.tight_layout()
        figp = os.path.join(out_dir, "fig_ekc_summary.png")
        plt.savefig(figp, dpi=160, bbox_inches="tight"); plt.close()
        print(f"Saved: {figp}")

    # ── save per-pair npz + summary json ─────────────────────────────────────
    npz_path = os.path.join(out_dir, "ekc_per_pair.npz")
    np.savez_compressed(
        npz_path,
        ids=signals["ids"], group=signals["group"],
        gold_a=signals["gold_a"], gold_b=signals["gold_b"],
        lcp=signals["lcp"],
        **{k: v for k, v in signals.items()
           if k not in ("ids","group","gold_a","gold_b","lcp")
           and v is not None
           and isinstance(v, np.ndarray)},
    )
    print(f"Saved: {npz_path}")

    # Compact summary scalars
    def _peak_layer(auroc_arr: np.ndarray) -> Dict[str, float]:
        if auroc_arr is None or np.all(np.isnan(auroc_arr)):
            return {"value": float("nan"), "layer": -1}
        ell = int(np.nanargmax(auroc_arr))
        return {"value": float(auroc_arr[ell]), "layer": ell}

    summary = {
        "model":      args.model_name,
        "dataset":    args.dataset,
        "n_total_triplets": len(triplets),
        "group_counts": counts,
        "n_F_N":      int(np.sum(signals["group"] == "F_N")),
        "n_C":        int(np.sum(signals["group"] == "C")),
        "L_plus_1":   L_plus_1,
        "max_length": args.max_length,
        "schemes":    list(schemes),
        "auroc_peak": {
            scheme: {k: _peak_layer(v) for k, v in auroc_data[scheme].items()}
            for scheme in schemes
        },
        "auroc_final_layer": {
            scheme: {k: float(v[-1]) if v is not None and not np.isnan(v[-1])
                     else None
                     for k, v in auroc_data[scheme].items()}
            for scheme in schemes
        },
        "group_curve_late_layer_diff": {
            scheme: {
                "R_l_F_N_minus_C_late": float(
                    np.nanmean(curves_data[scheme]["R_l"]["mean_F_N"][int(0.7*L_plus_1):])
                  - np.nanmean(curves_data[scheme]["R_l"]["mean_C"][int(0.7*L_plus_1):])
                )
            } for scheme in schemes
        },
        "onset_R_l_AUROC_at_0.65": {
            scheme: first_cross(
                auroc_data[scheme]["R_l (E^b - K^closed)"], 0.65, ascending=True,
            ) for scheme in schemes
        },
        "criteria": {
            "C1_group_separation_late_R_FN_gt_C":
                bool(np.nanmean(curves_data["mean"]["R_l"]["mean_F_N"][int(0.7*L_plus_1):])
                     > np.nanmean(curves_data["mean"]["R_l"]["mean_C"][int(0.7*L_plus_1):])),
            "C2_R_AUROC_peak_ge_0.65":
                bool(_peak_layer(auroc_data["mean"]["R_l (E^b - K^closed)"])["value"] >= 0.65),
            "C3_R_dominates_components_at_peak": bool(
                _peak_layer(auroc_data["mean"]["R_l (E^b - K^closed)"])["value"]
                >= max(
                    _peak_layer(auroc_data["mean"]["E^b_l (evidence)"])["value"],
                    _peak_layer(auroc_data["mean"]["-K^closed_l (knowledge)"])["value"],
                )
            ),
        },
    }

    sp = os.path.join(out_dir, "ekc_summary.json")
    with open(sp, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved: {sp}")

    # ── console summary ──────────────────────────────────────────────────────
    print("\n── EKC summary ─────────────────────────────────────────────────")
    print(f"  pairs   : F_N = {summary['n_F_N']}  |  C = {summary['n_C']}  "
          f"(L+1 = {L_plus_1})")
    for scheme in schemes:
        peak = _peak_layer(auroc_data[scheme]["R_l (E^b - K^closed)"])
        peakE = _peak_layer(auroc_data[scheme]["E^b_l (evidence)"])
        peakK = _peak_layer(auroc_data[scheme]["-K^closed_l (knowledge)"])
        print(f"  [{scheme:>5}] "
              f"AUROC peak  R_l = {peak['value']:.3f} @ ℓ{peak['layer']:>2}  "
              f"E^b_l = {peakE['value']:.3f} @ ℓ{peakE['layer']:>2}  "
              f"-K_l = {peakK['value']:.3f} @ ℓ{peakK['layer']:>2}")
    crit = summary["criteria"]
    print(f"  Criterion 1 (group sep, late layers)        : {crit['C1_group_separation_late_R_FN_gt_C']}")
    print(f"  Criterion 2 (R_l AUROC peak ≥ 0.65)         : {crit['C2_R_AUROC_peak_ge_0.65']}")
    print(f"  Criterion 3 (R_l ≥ max(E^b_l, -K^closed_l))  : {crit['C3_R_dominates_components_at_peak']}")


if __name__ == "__main__":
    main()
