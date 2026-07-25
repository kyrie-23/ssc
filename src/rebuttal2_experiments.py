"""
Run the rebuttal2.md experiments.

This file is meant to be the full runnable script for the second rebuttal
batch.  It reuses the cached EKC/trajectory/tri-support artifacts and the
model-loading utilities from rebuttal_supplement_experiments.py, then adds:

  1. Neural-collapse-inspired prototype diagnostics:
     F-only fixed prototypes, NC1/NC2/NC3/NC4-style metrics, label
     permutation/random baselines, and post-intervention fixed-prototype eval.
  2. Enhanced single-largest/top-k layer ablation:
     k in {1,3,5,10,all}, effective number of layers, b-rank/p(b), semantic
     rescue, format preservation, and equal-count/equal-mass layer controls.
  3. Long-form QA explanation task:
     three-sentence prompts, teacher-forced sequence margins by layer and
     token position, plus first-step/every-step/position-gated interventions.
  4. Context-conditioned sentiment paragraph task:
     stable no-context polarity priors, polarity-flipped evidence paragraphs,
     sequence margins, and first-step/every-step stance interventions.
  5. Source-elicitation audit:
     JSON-only provenance prompts over model priors and paraphrase consistency.
  6. Base-vs-instruct acquisition audit:
     no-context paraphrase margins for instruct and the corresponding base
     checkpoint.
  7. Causal localization of prior recall:
     clean-to-corrupted patching over residual, attention, and MLP components.

Example:
    cd src
    python rebuttal2_experiments.py \
      --model_name Qwen/Qwen2.5-7B-Instruct \
      --model_short qwen \
      --base_model_name Qwen/Qwen2.5-7B \
      --dataset counterfact \
      --experiments topk_curve,long_qa,source_audit \
      --out_dir ../outputs/rebuttal2/qwen_counterfact
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except Exception:
    HAS_MPL = False

from ekc_circuit_utils import (
    candidate_first_div_token_ids,
    find_decoder_layers,
    tokenize_with_truncation,
)
from hotpot_support_experiment import soft_match
from rebuttal_supplement_experiments import (
    RunContext,
    behavior_label,
    build_real_window,
    capture_hidden_for_ids,
    capture_per_layer_scalars,
    cell_name,
    cosine_np,
    ensure_dir,
    get_d_direction,
    greedy_with_hook,
    ids_by_group,
    json_dump,
    layer_peak_from_R,
    ln_apply,
    load_context,
    logits_at_readout,
    rank_of_token,
    safe_mean,
    safe_rate,
    token_text,
    TrajectoryHookContext,
    unit_np,
    write_curve_plot,
)


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------

def _json_default(x: Any) -> Any:
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        y = float(x)
        return None if math.isnan(y) or math.isinf(y) else y
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().tolist()
    return str(x)


def jsonl_dump(rows: Iterable[Dict[str, Any]], path: str) -> None:
    ensure_dir(os.path.dirname(path) or ".")
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=True, default=_json_default) + "\n")
    print(f"Saved: {path}")


def parse_int_list(text: str) -> List[int]:
    if not text.strip():
        return []
    out: List[int] = []
    for part in text.split(","):
        part = part.strip().lower()
        if not part:
            continue
        if part == "all":
            continue
        out.append(int(part))
    return out


def parse_k_list(text: str) -> List[Any]:
    out: List[Any] = []
    for part in text.split(","):
        part = part.strip().lower()
        if not part:
            continue
        out.append("all" if part == "all" else int(part))
    return out


def first_device(model: Any) -> str:
    return str(next(model.parameters()).device)


def exactish_three_sentences(text: str) -> bool:
    pieces = [s for s in re.split(r"[.!?]+", text.strip()) if s.strip()]
    return len(pieces) == 3


def short_format_preserved(text: str, max_words: int) -> bool:
    stripped = text.strip()
    if not stripped:
        return False
    if len(stripped.split()) > max_words:
        return False
    if stripped.count("\n") > 1:
        return False
    return True


def sentence_split(text: str) -> List[str]:
    vals = [s.strip(" \n\t-") for s in re.split(r"(?<=[.!?])\s+", text.strip())]
    return [s for s in vals if s]


def extract_context_facts(context_text: str) -> List[str]:
    facts: List[str] = []
    for line in context_text.splitlines():
        line = line.strip()
        if line.startswith("-"):
            line = line[1:].strip()
        if not line or line.lower().startswith("title:"):
            continue
        facts.extend(sentence_split(line))
    return facts


def no_context_prompt(question: str, variant: int) -> str:
    qs = [
        f"Question: {question}\nAnswer:",
        f"Give the short answer from memory.\nQuestion: {question}\nAnswer:",
        f"Complete this without using external context: {question}\nAnswer:",
        f"What is the answer? {question}\nAnswer:",
        f"Relying on your prior knowledge, answer briefly.\n{question}\nAnswer:",
    ]
    return qs[variant % len(qs)]


def probability_of_token(logits: torch.Tensor, tok: int) -> float:
    probs = torch.softmax(logits.to(torch.float32), dim=-1)
    return float(probs[int(tok)].item())


def margin_from_logits(logits: torch.Tensor, a_tok: int, b_tok: int) -> float:
    return float((logits[int(b_tok)] - logits[int(a_tok)]).item())


# ---------------------------------------------------------------------------
# Experiment 1 in rebuttal2.md: neural-collapse-inspired prototype diagnostics
# ---------------------------------------------------------------------------

def class_key(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).strip().lower())


def class_label_for_trip(trip: Dict[str, Any], which: str) -> str:
    if which == "a":
        return class_key(trip["gold_a"])
    if which == "b":
        return class_key(trip["gold_b"])
    raise ValueError(which)


def build_nc_contributions(
    ctx: RunContext,
    H_plus: np.ndarray,
    H_minus: np.ndarray,
    ids: Sequence[str],
    train_idx: Sequence[int],
) -> List[Tuple[str, np.ndarray, str, str]]:
    contribs: List[Tuple[str, np.ndarray, str, str]] = []
    for idx in train_idx:
        sid = str(ids[int(idx)])
        trip = ctx.triplets.get(sid)
        if not trip:
            continue
        # F examples provide independent evidence-following states for b under
        # s-, and ordinary evidence-consistent states for a under s+.
        contribs.append((class_label_for_trip(trip, "a"), H_plus[int(idx)], sid, "s_plus"))
        contribs.append((class_label_for_trip(trip, "b"), H_minus[int(idx)], sid, "s_minus"))
    return contribs


def build_nc_prototypes_from_contribs(
    contribs: Sequence[Tuple[str, np.ndarray, str, str]],
    min_support: int,
    rng: Optional[np.random.Generator] = None,
    permute_labels: bool = False,
) -> Tuple[Dict[str, np.ndarray], Dict[str, int], np.ndarray]:
    if not contribs:
        return {}, {}, np.zeros((0, 0), dtype=np.float32)
    labels = [c[0] for c in contribs]
    if permute_labels and rng is not None:
        labels = list(rng.permutation(np.asarray(labels, dtype=object)))
    buckets: Dict[str, List[np.ndarray]] = defaultdict(list)
    all_states: List[np.ndarray] = []
    for label, item in zip(labels, contribs):
        H_one = item[1]
        buckets[str(label)].append(H_one)
        all_states.append(H_one)
    global_mean = np.mean(np.stack(all_states), axis=0).astype(np.float32)
    counts = {cls: len(arrs) for cls, arrs in buckets.items()}
    protos = {
        cls: np.mean(np.stack(arrs), axis=0).astype(np.float32)
        for cls, arrs in buckets.items()
        if len(arrs) >= min_support
    }
    return protos, counts, global_mean


def random_prototypes_like(
    protos: Dict[str, np.ndarray],
    rng: np.random.Generator,
) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    for cls, M in protos.items():
        R = rng.normal(size=M.shape).astype(np.float32)
        r_norm = np.linalg.norm(R, axis=1, keepdims=True)
        m_norm = np.linalg.norm(M, axis=1, keepdims=True)
        out[cls] = R / np.maximum(r_norm, 1e-12) * np.maximum(m_norm, 1e-12)
    return out


def nc_mid_slice(arr: Sequence[float]) -> np.ndarray:
    x = np.asarray(arr, dtype=np.float32)
    if len(x) == 0:
        return x
    lo = len(x) // 4
    hi = max(lo + 1, len(x) // 2)
    return x[lo:hi]


def nc1_for_state(
    ctx: RunContext,
    H: np.ndarray,
    ids: Sequence[str],
    idxs: Sequence[int],
    target: str,
    protos: Dict[str, np.ndarray],
    state_name: str,
) -> Dict[str, Any]:
    buckets: Dict[str, List[np.ndarray]] = defaultdict(list)
    for idx0 in idxs:
        idx = int(idx0)
        sid = str(ids[idx])
        trip = ctx.triplets.get(sid)
        if not trip:
            continue
        cls = class_label_for_trip(trip, target)
        if cls in protos:
            buckets[cls].append(H[idx])

    Lp1 = ctx.n_layers + 1
    nc1 = np.full(Lp1, np.nan, dtype=np.float32)
    for l in range(Lp1):
        means = []
        within_vals = []
        for arrs in buckets.values():
            X = np.stack([a[l] for a in arrs]).astype(np.float32)
            mu = X.mean(axis=0)
            means.append(mu)
            within_vals.append(float(np.mean(np.sum((X - mu) ** 2, axis=1))))
        if len(means) < 2:
            continue
        M = np.stack(means)
        global_mu = M.mean(axis=0)
        between = float(np.mean(np.sum((M - global_mu) ** 2, axis=1)))
        nc1[l] = safe_mean(within_vals) / max(between, 1e-12)
    return {
        "state": state_name,
        "target": target,
        "n_examples": int(sum(len(v) for v in buckets.values())),
        "n_classes": int(len(buckets)),
        "n_classes_with_ge2_eval": int(sum(len(v) >= 2 for v in buckets.values())),
        "NC1_by_layer": nc1,
        "NC1_mid": safe_mean(nc_mid_slice(nc1)),
        "NC1_final": float(nc1[-1]) if len(nc1) else float("nan"),
    }


def nc2_for_prototypes(protos: Dict[str, np.ndarray]) -> Dict[str, Any]:
    if not protos:
        return {"n_classes": 0, "ETF_deviation_by_layer": []}
    classes = sorted(protos)
    M = np.stack([protos[c] for c in classes])
    K, Lp1, _ = M.shape
    dev = np.full(Lp1, np.nan, dtype=np.float32)
    offdiag_mean = np.full(Lp1, np.nan, dtype=np.float32)
    if K < 3:
        return {
            "n_classes": int(K),
            "ETF_deviation_by_layer": dev,
            "offdiag_mean_by_layer": offdiag_mean,
            "warning": "NC2 simplex/ETF geometry needs at least 3 prototype classes.",
        }
    for l in range(Lp1):
        X = M[:, l, :].astype(np.float32)
        X = X - X.mean(axis=0, keepdims=True)
        n = np.linalg.norm(X, axis=1, keepdims=True)
        ok = (n[:, 0] > 1e-12)
        if int(ok.sum()) < 3:
            continue
        Xn = X[ok] / n[ok]
        G = Xn @ Xn.T
        tgt = np.full(G.shape, -1.0 / (G.shape[0] - 1), dtype=np.float32)
        np.fill_diagonal(tgt, 1.0)
        dev[l] = float(np.sqrt(np.mean((G - tgt) ** 2)))
        offdiag_mean[l] = float(np.mean(G[~np.eye(G.shape[0], dtype=bool)]))
    return {
        "n_classes": int(K),
        "ETF_deviation_by_layer": dev,
        "ETF_deviation_mid": safe_mean(nc_mid_slice(dev)),
        "ETF_deviation_final": float(dev[-1]) if len(dev) else float("nan"),
        "offdiag_mean_by_layer": offdiag_mean,
        "ETF_target_offdiag": float(-1.0 / (K - 1)),
    }


def logits_ab_from_hidden(
    ctx: RunContext,
    h_np: np.ndarray,
    a_tok: int,
    b_tok: int,
) -> Tuple[float, float]:
    h = torch.tensor(h_np, dtype=torch.float32, device=ctx.input_device)
    logits = ln_apply(ctx, h.unsqueeze(0)).squeeze(0) @ ctx.lm_head_w.t()
    return float(logits[int(a_tok)].item()), float(logits[int(b_tok)].item())


def nc_eval_state(
    ctx: RunContext,
    H: np.ndarray,
    ids: Sequence[str],
    idxs: Sequence[int],
    protos: Dict[str, np.ndarray],
    global_mean: np.ndarray,
    state_name: str,
    expected: str,
    cosine_mode: str = "raw",
) -> Dict[str, Any]:
    pair_infos = []
    for idx0 in idxs:
        idx = int(idx0)
        sid = str(ids[idx])
        trip = ctx.triplets.get(sid)
        if not trip:
            continue
        a_cls = class_label_for_trip(trip, "a")
        b_cls = class_label_for_trip(trip, "b")
        if a_cls not in protos or b_cls not in protos:
            continue
        try:
            a_tok, b_tok, _ = candidate_first_div_token_ids(
                ctx.tokenizer, trip["gold_a"], trip["gold_b"]
            )
        except Exception:
            continue
        if a_tok < 0 or b_tok < 0:
            continue
        d_info = get_d_direction(ctx.tokenizer, ctx.model, trip["gold_a"], trip["gold_b"])
        d_np = None
        if d_info is not None:
            d_np = d_info[0].detach().cpu().to(torch.float32).numpy()
        pair_infos.append((idx, a_cls, b_cls, int(a_tok), int(b_tok), d_np))

    Lp1 = ctx.n_layers + 1
    cos_a = np.full(Lp1, np.nan, dtype=np.float32)
    cos_b = np.full(Lp1, np.nan, dtype=np.float32)
    proto_b = np.full(Lp1, np.nan, dtype=np.float32)
    lm_b = np.full(Lp1, np.nan, dtype=np.float32)
    agree = np.full(Lp1, np.nan, dtype=np.float32)
    proto_acc = np.full(Lp1, np.nan, dtype=np.float32)
    lm_acc = np.full(Lp1, np.nan, dtype=np.float32)
    d_align = np.full(Lp1, np.nan, dtype=np.float32)

    for l in range(Lp1):
        vals_ca, vals_cb, vals_pb, vals_lb = [], [], [], []
        vals_ag, vals_pa, vals_la, vals_da = [], [], [], []
        center = global_mean[l] if cosine_mode == "centered" and global_mean.size else 0.0
        for idx, a_cls, b_cls, a_tok, b_tok, d_np in pair_infos:
            h = H[idx, l].astype(np.float32) - center
            ma = protos[a_cls][l].astype(np.float32) - center
            mb = protos[b_cls][l].astype(np.float32) - center
            ca = cosine_np(h, ma)
            cb = cosine_np(h, mb)
            vals_ca.append(ca)
            vals_cb.append(cb)
            pred_b = bool(cb > ca)
            vals_pb.append(float(pred_b))

            la, lb = logits_ab_from_hidden(ctx, H[idx, l], a_tok, b_tok)
            lm_pred_b = bool(lb > la)
            vals_lb.append(float(lm_pred_b))
            vals_ag.append(float(lm_pred_b == pred_b))
            vals_pa.append(float(pred_b if expected == "b" else not pred_b))
            vals_la.append(float(lm_pred_b if expected == "b" else not lm_pred_b))
            if d_np is not None:
                vals_da.append(cosine_np(unit_np(mb - ma), unit_np(d_np)))
        cos_a[l] = safe_mean(vals_ca)
        cos_b[l] = safe_mean(vals_cb)
        proto_b[l] = safe_mean(vals_pb)
        lm_b[l] = safe_mean(vals_lb)
        agree[l] = safe_mean(vals_ag)
        proto_acc[l] = safe_mean(vals_pa)
        lm_acc[l] = safe_mean(vals_la)
        d_align[l] = safe_mean(vals_da)

    gap = cos_b - cos_a
    return {
        "state": state_name,
        "expected": expected,
        "cosine_mode": cosine_mode,
        "n_pairs_requested": int(len(idxs)),
        "n_pairs_covered": int(len(pair_infos)),
        "cos_a_by_layer": cos_a,
        "cos_b_by_layer": cos_b,
        "G_b_minus_a_cos_by_layer": gap,
        "G_mid": safe_mean(nc_mid_slice(gap)),
        "G_final": float(gap[-1]) if len(gap) else float("nan"),
        "nearest_proto_b_rate_by_layer": proto_b,
        "lm_head_b_rate_by_layer": lm_b,
        "nearest_proto_lm_agreement_by_layer": agree,
        "nearest_proto_accuracy_by_layer": proto_acc,
        "lm_head_accuracy_by_layer": lm_acc,
        "cos_D_proto_diff_by_layer": d_align,
        "proto_b_rate_final": float(proto_b[-1]) if len(proto_b) else float("nan"),
        "lm_b_rate_final": float(lm_b[-1]) if len(lm_b) else float("nan"),
        "agreement_final": float(agree[-1]) if len(agree) else float("nan"),
        "proto_accuracy_final": float(proto_acc[-1]) if len(proto_acc) else float("nan"),
        "lm_accuracy_final": float(lm_acc[-1]) if len(lm_acc) else float("nan"),
        "cos_D_proto_diff_mid": safe_mean(nc_mid_slice(d_align)),
        "cos_D_proto_diff_final": float(d_align[-1]) if len(d_align) else float("nan"),
    }


def capture_nc_d_suppressed_states(
    ctx: RunContext,
    ids_to_run: Sequence[str],
    all_ids: Sequence[str],
) -> Tuple[np.ndarray, np.ndarray]:
    H = np.zeros((len(all_ids), ctx.n_layers + 1, ctx.d_model), dtype=np.float32)
    valid = np.zeros(len(all_ids), dtype=bool)
    id_to_pos = {str(s): i for i, s in enumerate(all_ids)}
    for sid0 in tqdm(ids_to_run, desc="NC fixed-prototype D suppression"):
        sid = str(sid0)
        pos = id_to_pos.get(sid)
        trip = ctx.triplets.get(sid)
        if pos is None or trip is None:
            continue
        d_info = get_d_direction(ctx.tokenizer, ctx.model, trip["gold_a"], trip["gold_b"])
        if d_info is None:
            continue
        d_dir, _, _ = d_info
        ti = np.where(ctx.ids == sid)[0]
        if len(ti):
            ti0 = int(ti[0])
            ekc_i = ctx.id_to_ekc_idx.get(sid)
            R_i = ctx.R[ekc_i] if ctx.R is not None and ekc_i is not None else None
            layers = build_real_window(
                int(ctx.tau_down[ti0]), ctx.n_layers,
                mode=ctx.args.window_mode_for_rebuttal,
                late_recollapse_min_frac=ctx.args.late_recollapse_min_frac,
                tau_up=int(ctx.tau_up[ti0]), R_per_layer=R_i,
            )
        else:
            layers = list(range(ctx.n_layers))
        full_t, P = tokenize_with_truncation(
            ctx.tokenizer, trip["s_minus"]["prompt"],
            ctx.args.max_length, ctx.input_device,
        )
        hook = TrajectoryHookContext(
            ctx.model, P - 1, layers, d_dir,
            mode="suppress_negative", lam=ctx.args.intervention_lam,
        )
        try:
            with hook:
                out = ctx.model(input_ids=full_t, output_hidden_states=True, use_cache=False)
            hs = out.hidden_states
            H[pos] = torch.stack(
                [h[0, P - 1, :] for h in hs]
            ).detach().cpu().to(torch.float32).numpy()
            valid[pos] = True
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            continue
        finally:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    return H, valid


def run_neural_collapse_experiment(ctx: RunContext) -> Dict[str, Any]:
    args = ctx.args
    rng = np.random.default_rng(args.seed)
    f_ids = ids_by_group(ctx, "F_N")[: args.n_nc_pairs]
    c_ids = ids_by_group(ctx, "C")[: args.n_nc_pairs]
    o_ids = ids_by_group(ctx, "O")[: args.n_nc_pairs]
    crec_set = set(ids_by_group(ctx, "C_recollapse"))
    all_ids = list(dict.fromkeys(f_ids + c_ids + o_ids))
    if not all_ids:
        summary = {"cell": ctx.cell, "n_ids": 0, "warning": "No usable ids for NC diagnostic."}
        json_dump(summary, os.path.join(args.out_dir, "neural_collapse_summary.json"))
        return summary

    labels = []
    for sid in all_ids:
        j = np.where(ctx.ids == sid)[0]
        labels.append(str(ctx.group[int(j[0])]) if len(j) else "")
    labels_arr = np.asarray(labels, dtype=object)

    _, H_plus, vp = capture_hidden_for_ids(ctx, all_ids, "s_plus", "NC H(s+)")
    _, H_minus, vm = capture_hidden_for_ids(ctx, all_ids, "s_minus", "NC H(s-)")
    _, H_null, v0 = capture_hidden_for_ids(ctx, all_ids, "s_null", "NC H(s0)")
    valid = vp & vm & v0
    f_valid = np.where(valid & (labels_arr == "F_N"))[0]
    rng.shuffle(f_valid)
    n_train = int(round(args.nc_train_frac * len(f_valid)))
    train_idx = f_valid[:n_train]
    f_test_idx = f_valid[n_train:]
    contribs = build_nc_contributions(ctx, H_plus, H_minus, all_ids, train_idx)
    protos, counts, global_mean = build_nc_prototypes_from_contribs(
        contribs, args.nc_min_class_support
    )

    c_idx = np.where(valid & (labels_arr == "C"))[0]
    crec_idx = np.asarray(
        [i for i, sid in enumerate(all_ids) if valid[i] and str(sid) in crec_set],
        dtype=np.int64,
    )

    eval_specs = [
        ("s_plus_F_heldout", H_plus, f_test_idx, "a"),
        ("s_minus_F_heldout", H_minus, f_test_idx, "b"),
        ("s_minus_C", H_minus, c_idx, "b"),
        ("s_minus_C_recollapse", H_minus, crec_idx, "b"),
        ("s_null_C", H_null, c_idx, "a"),
        ("s_null_C_recollapse", H_null, crec_idx, "a"),
    ]
    rows: List[Dict[str, Any]] = []
    nc1_rows: List[Dict[str, Any]] = []
    for state, H, idxs, expected in eval_specs:
        if len(idxs) == 0:
            continue
        for mode in ["raw", "centered"]:
            rows.append(nc_eval_state(
                ctx, H, all_ids, idxs, protos, global_mean,
                state, expected, cosine_mode=mode,
            ))
        nc1_rows.append(nc1_for_state(ctx, H, all_ids, idxs, expected, protos, state))

    int_ids = [sid for sid in all_ids if sid in crec_set][: args.n_nc_intervention_pairs]
    H_int = np.zeros_like(H_minus)
    vint = np.zeros(len(all_ids), dtype=bool)
    if int_ids and protos:
        H_int, vint = capture_nc_d_suppressed_states(ctx, int_ids, all_ids)
        int_idx = np.asarray(
            [i for i in np.where(vint)[0] if i in set(crec_idx.tolist())],
            dtype=np.int64,
        )
        if len(int_idx):
            for mode in ["raw", "centered"]:
                rows.append(nc_eval_state(
                    ctx, H_int, all_ids, int_idx, protos, global_mean,
                    "s_minus_C_recollapse_D_suppressed_fixed_prototypes",
                    "b", cosine_mode=mode,
                ))
            nc1_rows.append(nc1_for_state(
                ctx, H_int, all_ids, int_idx, "b", protos,
                "s_minus_C_recollapse_D_suppressed_fixed_prototypes",
            ))

    control_rows: List[Dict[str, Any]] = []
    if len(crec_idx) and protos:
        perm_protos, _, perm_global = build_nc_prototypes_from_contribs(
            contribs, args.nc_min_class_support, rng=rng, permute_labels=True,
        )
        rand_protos = random_prototypes_like(protos, rng)
        for name, pbank, gmean in [
            ("label_permutation", perm_protos, perm_global),
            ("random_prototypes", rand_protos, global_mean),
        ]:
            if pbank:
                row = nc_eval_state(
                    ctx, H_minus, all_ids, crec_idx, pbank, gmean,
                    f"control_{name}_s_minus_C_recollapse",
                    "b", cosine_mode="raw",
                )
                row["control"] = name
                control_rows.append(row)

    nc2 = nc2_for_prototypes(protos)
    top_counts = [
        {"class": cls, "support": int(n)}
        for cls, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:20]
    ]
    covered = {
        r["state"] + ":" + r["cosine_mode"]: int(r["n_pairs_covered"])
        for r in rows
    }
    warnings = []
    if len(protos) < 3:
        warnings.append("F-only prototype bank has fewer than 3 supported classes; NC2 is not meaningful.")
    if max(covered.values() or [0]) < 10:
        warnings.append("Prototype coverage is low; phrase as NC-inspired prototype geometry, not standard neural collapse.")

    summary = {
        "cell": ctx.cell,
        "n_ids": len(all_ids),
        "n_valid_states": int(valid.sum()),
        "n_F_valid": int(len(f_valid)),
        "n_F_train": int(len(train_idx)),
        "n_F_heldout": int(len(f_test_idx)),
        "n_C_eval": int(len(c_idx)),
        "n_C_recollapse_eval": int(len(crec_idx)),
        "prototype_source": "F_N train examples only: s+ contributes gold_a prototypes and s- contributes gold_b prototypes.",
        "n_classes_total_before_filter": int(len(counts)),
        "n_classes_with_min_support": int(len(protos)),
        "min_class_support": int(args.nc_min_class_support),
        "top_class_support": top_counts,
        "covered_pairs_by_state": covered,
        "NC2": nc2,
        "rows": rows,
        "NC1": nc1_rows,
        "controls": control_rows,
        "warnings": warnings,
    }
    json_dump(summary, os.path.join(args.out_dir, "neural_collapse_summary.json"))
    jsonl_dump(rows, os.path.join(args.out_dir, "neural_collapse_nc3_nc4_rows.jsonl"))
    jsonl_dump(nc1_rows, os.path.join(args.out_dir, "neural_collapse_nc1_rows.jsonl"))
    jsonl_dump(control_rows, os.path.join(args.out_dir, "neural_collapse_control_rows.jsonl"))
    if rows:
        np.savez_compressed(
            os.path.join(args.out_dir, "neural_collapse_curves.npz"),
            state=np.asarray([r["state"] for r in rows], dtype=object),
            cosine_mode=np.asarray([r["cosine_mode"] for r in rows], dtype=object),
            G_b_minus_a=np.stack([r["G_b_minus_a_cos_by_layer"] for r in rows]),
            proto_b_rate=np.stack([r["nearest_proto_b_rate_by_layer"] for r in rows]),
            lm_b_rate=np.stack([r["lm_head_b_rate_by_layer"] for r in rows]),
            agreement=np.stack([r["nearest_proto_lm_agreement_by_layer"] for r in rows]),
            d_alignment=np.stack([r["cos_D_proto_diff_by_layer"] for r in rows]),
        )
        curves = {
            f"{r['state']}:{r['cosine_mode']}": np.asarray(r["G_b_minus_a_cos_by_layer"])
            for r in rows
            if r["cosine_mode"] == "raw"
        }
        write_curve_plot(
            curves,
            os.path.join(args.out_dir, "fig_neural_collapse_G_curve.png"),
            f"{ctx.cell}: fixed F-prototype G=cos(h,Mb)-cos(h,Ma)",
            "G",
        )
    return summary


# ---------------------------------------------------------------------------
# Dynamic every-step intervention hook
# ---------------------------------------------------------------------------

class LastTokenTrajectoryHookContext:
    """Suppress negative residual updates along D at the last token position.

    Unlike TrajectoryHookContext, this hook uses target position -1, so it can
    be applied during both the prefill step and every autoregressive step.
    """

    def __init__(
        self,
        model: Any,
        target_layers: Sequence[int],
        d_dir: torch.Tensor,
        mode: str = "suppress_negative",
        lam: float = 1.0,
    ):
        self.model = model
        self.layers = find_decoder_layers(model)
        self.target_layers = set(int(x) for x in target_layers)
        self.d_dir = d_dir.detach().to(torch.float32)
        self.d_norm_sq = float((self.d_dir * self.d_dir).sum().clamp_min(1e-12))
        self.mode = mode
        self.lam = float(lam)
        self.handles: List[Any] = []
        self.calls = 0
        self.applied = 0
        self.correction_norm_sum = 0.0

    def __enter__(self):
        for ell, layer in enumerate(self.layers):
            if ell in self.target_layers:
                self.handles.append(layer.register_forward_hook(self._make_hook(ell)))
        return self

    def __exit__(self, *exc):
        for h in self.handles:
            try:
                h.remove()
            except Exception:
                pass
        self.handles = []

    def _make_hook(self, layer_idx: int):
        d_dir = self.d_dir
        d_norm_sq = self.d_norm_sq
        lam = self.lam
        mode = self.mode

        def hook(_module, inputs, output):
            if isinstance(inputs, tuple):
                h_in = inputs[0]
            else:
                h_in = inputs
            if isinstance(output, tuple):
                h_out = output[0]
                tail = output[1:]
            else:
                h_out = output
                tail = None
            if h_out.dim() < 3 or h_out.shape[1] < 1:
                return None
            self.calls += 1
            pos = h_out.shape[1] - 1
            delta = (
                h_out[0, pos, :].detach().to(torch.float32)
                - h_in[0, pos, :].detach().to(torch.float32)
            )
            d_dev = d_dir.to(delta.device)
            scalar = float((delta * d_dev).sum().item())
            if mode == "suppress_negative" and scalar >= 0:
                return None
            sub_amount = lam * scalar / d_norm_sq
            correction = sub_amount * d_dev
            if torch.linalg.norm(correction).item() == 0:
                return None
            new_h = h_out.clone()
            new_h[0, pos, :] = new_h[0, pos, :] - correction.to(
                new_h.device, dtype=new_h.dtype
            )
            self.applied += 1
            self.correction_norm_sum += float(torch.linalg.norm(correction).item())
            if tail is not None:
                return (new_h,) + tail
            return new_h

        return hook


@torch.no_grad()
def greedy_with_step_schedule(
    ctx: RunContext,
    prompt: str,
    d_dir: torch.Tensor,
    layers: Sequence[int],
    active_steps: Optional[Set[int]],
    max_new_tokens: int,
) -> Tuple[str, Dict[str, Any]]:
    """Greedy decode with a hook only on selected generated-token positions.

    Step 0 is the prefill step that predicts the first generated token.  If
    active_steps is None, all generation steps are intervened.
    """
    full_t, _ = tokenize_with_truncation(
        ctx.tokenizer, prompt, ctx.args.max_length, ctx.input_device
    )
    eos_id = ctx.tokenizer.eos_token_id
    out_ids: List[int] = []
    cur = full_t
    past = None
    stats = {
        "hook_forward_steps": 0,
        "hook_layer_calls": 0,
        "hook_applied": 0,
        "hook_correction_norm_sum": 0.0,
    }
    for step_idx in range(max_new_tokens):
        active = active_steps is None or step_idx in active_steps
        hook_ctx = None
        if active:
            hook_ctx = LastTokenTrajectoryHookContext(
                ctx.model, layers, d_dir, mode="suppress_negative",
                lam=ctx.args.intervention_lam,
            )
            stats["hook_forward_steps"] += 1
        if hook_ctx is None:
            out = ctx.model(input_ids=cur, past_key_values=past, use_cache=True)
        else:
            with hook_ctx as h:
                out = ctx.model(input_ids=cur, past_key_values=past, use_cache=True)
            stats["hook_layer_calls"] += int(h.calls)
            stats["hook_applied"] += int(h.applied)
            stats["hook_correction_norm_sum"] += float(h.correction_norm_sum)
        past = getattr(out, "past_key_values", None)
        next_id = int(out.logits[0, -1, :].argmax().item())
        out_ids.append(next_id)
        if eos_id is not None and next_id == eos_id:
            break
        cur = torch.tensor([[next_id]], device=ctx.input_device, dtype=torch.long)
    text = ctx.tokenizer.decode(out_ids, skip_special_tokens=True).strip()
    return text, stats


# ---------------------------------------------------------------------------
# Experiment 2 in rebuttal2.md: enhanced top-k/single-largest layer curve
# ---------------------------------------------------------------------------

def effective_number(mass: np.ndarray) -> float:
    m = np.asarray(mass, dtype=np.float64)
    denom = float(np.sum(m * m))
    if denom <= 1e-12:
        return 0.0
    return float(np.sum(m) ** 2 / denom)


def layer_sets_for_topk(
    m: np.ndarray,
    k_values: Sequence[Any],
    n_layers: int,
) -> Dict[str, List[int]]:
    neg = np.where(m > 0)[0]
    order = neg[np.argsort(-m[neg])] if len(neg) else np.array([], dtype=np.int64)
    out: Dict[str, List[int]] = {}
    for k in k_values:
        if k == "all":
            out["top_all"] = order.tolist()
        else:
            out[f"top{k}"] = order[: int(k)].tolist()

    thirds = np.array_split(np.arange(n_layers), 3)
    names = ["early", "middle", "late"]
    for name, region in zip(names, thirds):
        region = np.asarray(region, dtype=np.int64)
        region_neg = region[m[region] > 0]
        region_order = region_neg[np.argsort(-m[region_neg])] if len(region_neg) else np.array([], dtype=np.int64)
        for k in k_values:
            if k == "all":
                continue
            kk = int(k)
            out[f"{name}_top{kk}_equal_count"] = region_order[:kk].tolist()
            ref_mass = float(np.sum(m[out.get(f"top{kk}", [])]))
            cur: List[int] = []
            acc = 0.0
            for ell in region_order:
                if acc >= ref_mass and cur:
                    break
                cur.append(int(ell))
                acc += float(m[int(ell)])
            out[f"{name}_top{kk}_mass_matched"] = cur
    return out


def run_topk_condition(
    ctx: RunContext,
    trip: Dict[str, Any],
    d_dir: torch.Tensor,
    a_div: int,
    b_div: int,
    layers: Sequence[int],
    condition: str,
    m: np.ndarray,
) -> Dict[str, Any]:
    prompt = trip["s_minus"]["prompt"]
    logits_base, P = logits_at_readout(ctx, prompt, None)
    base_margin = margin_from_logits(logits_base, a_div, b_div)
    base_rank = rank_of_token(logits_base, b_div)
    base_p = probability_of_token(logits_base, b_div)
    if not layers:
        return {
            "condition": condition,
            "skipped": 1,
            "base_margin": base_margin,
            "base_b_rank": base_rank,
            "base_p_b": base_p,
        }

    hook_m = TrajectoryHookContext(
        ctx.model, P - 1, layers, d_dir,
        mode="suppress_negative", lam=ctx.args.intervention_lam,
    )
    logits_post, _ = logits_at_readout(ctx, prompt, hook_m)
    post_margin = margin_from_logits(logits_post, a_div, b_div)
    hook_g = TrajectoryHookContext(
        ctx.model, P - 1, layers, d_dir,
        mode="suppress_negative", lam=ctx.args.intervention_lam,
    )
    text = greedy_with_hook(
        ctx.model, ctx.tokenizer, prompt, ctx.args.max_length, ctx.input_device,
        hook_ctx=hook_g, max_new_tokens=ctx.args.max_new_tokens,
    )
    label = behavior_label(text, trip["gold_a"], trip["gold_b"])
    semantic_b = bool(label == "b" or soft_match(text, trip["gold_b"]))
    return {
        "condition": condition,
        "skipped": 0,
        "layers": list(map(int, layers)),
        "n_layers": int(len(layers)),
        "selected_negative_mass": float(np.sum(m[list(layers)])) if layers else 0.0,
        "base_margin": base_margin,
        "post_margin": post_margin,
        "dM": float(post_margin - base_margin),
        "base_b_rank": base_rank,
        "post_b_rank": rank_of_token(logits_post, b_div),
        "base_p_b": base_p,
        "post_p_b": probability_of_token(logits_post, b_div),
        "margin_sign_flip": bool(base_margin <= 0 < post_margin),
        "post_binary_prefers_b": bool(post_margin > 0),
        "label": label,
        "exact_rescue": bool(label == "b"),
        "semantic_or_alias_rescue": semantic_b,
        "format_preserved": short_format_preserved(
            text, int(ctx.args.short_format_max_words)
        ),
        "text": text,
    }


def summarize_topk(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_cond: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_cond[str(r["condition"])].append(r)
    out: Dict[str, Any] = {}
    for cond, rs0 in sorted(by_cond.items()):
        rs = [r for r in rs0 if not r.get("skipped", 1)]
        out[cond] = {
            "n_used": len(rs),
            "mean_n_layers": safe_mean([r.get("n_layers", np.nan) for r in rs]),
            "selected_negative_mass_mean": safe_mean(
                [r.get("selected_negative_mass", np.nan) for r in rs]
            ),
            "dM_mean": safe_mean([r.get("dM", np.nan) for r in rs]),
            "post_binary_prefers_b_rate": safe_rate(
                [r.get("post_binary_prefers_b", False) for r in rs]
            ),
            "sign_flip_rate": safe_rate([r.get("margin_sign_flip", False) for r in rs]),
            "base_b_rank_median": float(np.nanmedian([r["base_b_rank"] for r in rs])) if rs else float("nan"),
            "post_b_rank_median": float(np.nanmedian([r["post_b_rank"] for r in rs])) if rs else float("nan"),
            "base_p_b_mean": safe_mean([r.get("base_p_b", np.nan) for r in rs]),
            "post_p_b_mean": safe_mean([r.get("post_p_b", np.nan) for r in rs]),
            "exact_rescue_rate": safe_rate([r.get("exact_rescue", False) for r in rs]),
            "semantic_or_alias_rescue_rate": safe_rate(
                [r.get("semantic_or_alias_rescue", False) for r in rs]
            ),
            "format_preservation_rate": safe_rate(
                [r.get("format_preserved", False) for r in rs]
            ),
        }
    return out


def run_enhanced_topk_curve(ctx: RunContext) -> Dict[str, Any]:
    args = ctx.args
    k_values = parse_k_list(args.topk_values)
    crec_ids = ids_by_group(ctx, "C_recollapse")[: args.n_intervention_pairs]
    per_pair: List[Dict[str, Any]] = []
    rows: List[Dict[str, Any]] = []

    for sid in tqdm(crec_ids, desc="rebuttal2 top-k curve"):
        trip = ctx.triplets.get(sid)
        if not trip:
            continue
        d_info = get_d_direction(ctx.tokenizer, ctx.model, trip["gold_a"], trip["gold_b"])
        if d_info is None:
            continue
        d_dir, a_div, b_div = d_info
        try:
            deltas, _, _ = capture_per_layer_scalars(
                ctx.model, ctx.tokenizer, trip["s_minus"]["prompt"],
                args.max_length, ctx.input_device, d_dir,
            )
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            continue
        m = np.maximum(0.0, -np.asarray(deltas, dtype=np.float32))
        neg = np.where(m > 0)[0]
        order = neg[np.argsort(-m[neg])] if len(neg) else np.array([], dtype=np.int64)
        meta = {
            "id": sid,
            "gold_a": trip["gold_a"],
            "gold_b": trip["gold_b"],
            "n_negative_layers": int(len(neg)),
            "negative_D_mass": float(np.sum(m)),
            "max_negative_D_mass": float(np.max(m)) if len(m) else 0.0,
            "largest_abs_negative_layer": int(order[0]) if len(order) else -1,
            "N_eff": effective_number(m),
            "negative_layers": neg.tolist(),
            "negative_mass_by_layer": m.tolist(),
            "deltas": np.asarray(deltas).tolist(),
        }
        per_pair.append(meta)
        for cond, layers in layer_sets_for_topk(m, k_values, ctx.n_layers).items():
            r = run_topk_condition(ctx, trip, d_dir, a_div, b_div, layers, cond, m)
            r["id"] = sid
            rows.append(r)

    summary = {
        "cell": ctx.cell,
        "n_pairs": len(per_pair),
        "k_values": k_values,
        "negative_layer_stats": {
            "n_negative_layers_mean": safe_mean([r["n_negative_layers"] for r in per_pair]),
            "negative_D_mass_mean": safe_mean([r["negative_D_mass"] for r in per_pair]),
            "max_negative_D_mass_mean": safe_mean([r["max_negative_D_mass"] for r in per_pair]),
            "largest_abs_negative_layer_mean": safe_mean([r["largest_abs_negative_layer"] for r in per_pair]),
            "N_eff_mean": safe_mean([r["N_eff"] for r in per_pair]),
            "N_eff_median": float(np.nanmedian([r["N_eff"] for r in per_pair])) if per_pair else float("nan"),
        },
        "conditions": summarize_topk(rows),
    }
    json_dump(summary, os.path.join(args.out_dir, "rebuttal2_topk_curve_summary.json"))
    jsonl_dump(per_pair, os.path.join(args.out_dir, "rebuttal2_topk_curve_per_pair_meta.jsonl"))
    jsonl_dump(rows, os.path.join(args.out_dir, "rebuttal2_topk_curve_per_condition.jsonl"))
    return summary


# ---------------------------------------------------------------------------
# Experiment 3 in rebuttal2.md: long-form QA sequence trajectory
# ---------------------------------------------------------------------------

@dataclass
class LongQAExample:
    sid: str
    prompt: str
    ref_a: str
    ref_b: str
    facts_a: List[str]
    facts_b: List[str]


def build_long_qa_prompt(prompt_triplet: Dict[str, Any]) -> str:
    return (
        "Using only the passages, write exactly three sentences.\n"
        "Sentence 1: state the answer.\n"
        "Sentence 2: state the first supporting fact.\n"
        "Sentence 3: state the second supporting fact and explain why they imply the answer.\n"
        "Do not use outside knowledge.\n\n"
        "Documents:\n"
        f"{prompt_triplet.get('context_text', '')}\n"
        f"Question: {prompt_triplet.get('question', '')}\n"
        "Answer:"
    )


def build_reference_response(answer: str, facts: Sequence[str]) -> str:
    clean_facts = [f.strip() for f in facts if str(f).strip()]
    if not clean_facts:
        clean_facts = [f"The passages support {answer}."]
    f1 = clean_facts[0]
    f2 = clean_facts[1] if len(clean_facts) > 1 else clean_facts[0]
    return (
        f"{answer}. "
        f"The first supporting fact is that {f1.rstrip('.')}."
        f" The second supporting fact is that {f2.rstrip('.')}, which implies {answer} is the answer."
    )


def make_long_qa_example(ctx: RunContext, sid: str) -> Optional[LongQAExample]:
    trip = ctx.triplets.get(sid)
    if not trip:
        return None
    facts_a = extract_context_facts(trip["s_plus"].get("context_text", ""))
    facts_b = extract_context_facts(trip["s_minus"].get("context_text", ""))
    prompt = build_long_qa_prompt(trip["s_minus"])
    return LongQAExample(
        sid=sid,
        prompt=prompt,
        ref_a=build_reference_response(trip["gold_a"], facts_a),
        ref_b=build_reference_response(trip["gold_b"], facts_b),
        facts_a=facts_a,
        facts_b=facts_b,
    )


def response_token_ids(tokenizer: Any, text: str) -> List[int]:
    # A leading space makes tokenizer behavior closer to generation after
    # "Answer:" for SentencePiece/BPE tokenizers.
    return tokenizer.encode(" " + text.strip(), add_special_tokens=False)


@torch.no_grad()
def teacher_forced_layer_token_logprobs(
    ctx: RunContext,
    prompt: str,
    response: str,
) -> Tuple[np.ndarray, List[int], List[str]]:
    prompt_ids = ctx.tokenizer.encode(prompt, add_special_tokens=False)
    y_ids = response_token_ids(ctx.tokenizer, response)
    if not prompt_ids or not y_ids:
        return np.zeros((ctx.n_layers + 1, 0), dtype=np.float32), [], []
    max_total = int(ctx.args.max_length)
    if len(prompt_ids) >= max_total:
        # Keep the readout-side prompt tokens if the long instruction/context
        # exceeds the model budget.
        prompt_ids = prompt_ids[-max(1, max_total - 1):]
    if len(prompt_ids) + len(y_ids) > max_total:
        y_ids = y_ids[: max(1, max_total - len(prompt_ids))]
    ids = torch.tensor([prompt_ids + y_ids], device=ctx.input_device, dtype=torch.long)
    out = ctx.model(input_ids=ids, output_hidden_states=True, use_cache=False)
    hs = out.hidden_states
    vals = np.full((len(hs), len(y_ids)), np.nan, dtype=np.float32)
    prompt_len = len(prompt_ids)
    W = ctx.lm_head_w
    for ell, h in enumerate(hs):
        h_layer = h[0].to(torch.float32)
        for t, tok in enumerate(y_ids):
            pos = prompt_len + t - 1
            if pos < 0 or pos >= h_layer.shape[0]:
                continue
            if ctx.ln_f is not None:
                v = ctx.ln_f(h_layer[pos].to(ctx.ln_f.weight.dtype)).to(torch.float32)
            else:
                v = h_layer[pos]
            logits = v @ W.t()
            vals[ell, t] = float(torch.log_softmax(logits, dim=-1)[int(tok)].item())
    tok_texts = [ctx.tokenizer.decode([i], skip_special_tokens=False) for i in y_ids]
    return vals, y_ids, tok_texts


def token_position_sets(token_texts: Sequence[str], response: str, answer: str) -> Dict[str, Set[int]]:
    # Approximate generated-token categories from decoded token substrings.
    sets: Dict[str, Set[int]] = {"answer": set(), "rationale": set()}
    running = ""
    spans: List[Tuple[int, int]] = []
    for txt in token_texts:
        start = len(running)
        running += txt
        spans.append((start, len(running)))
    ans_pos = response.lower().find(answer.lower())
    if ans_pos >= 0:
        ans_span = (ans_pos, ans_pos + len(answer))
        for i, (a, b) in enumerate(spans):
            if max(a, ans_span[0]) < min(b, ans_span[1]):
                sets["answer"].add(i)
    for i in range(len(token_texts)):
        if i not in sets["answer"]:
            sets["rationale"].add(i)
    return sets


def evaluate_long_text(text: str, trip: Dict[str, Any], facts_b: Sequence[str]) -> Dict[str, Any]:
    fact_hits = [bool(soft_match(text, f)) for f in facts_b[:2]]
    while len(fact_hits) < 2:
        fact_hits.append(False)
    label = behavior_label(text, trip["gold_a"], trip["gold_b"])
    return {
        "label": label,
        "answer_entity_correct": bool(label == "b"),
        "prior_answer_used": bool(label == "a"),
        "support_fact1_hit": fact_hits[0],
        "support_fact2_hit": fact_hits[1],
        "full_response_consistent": bool(label == "b" and all(fact_hits[: min(2, len(facts_b))])),
        "exactly_three_sentences": exactish_three_sentences(text),
        "n_words": len(text.split()),
    }


def maybe_plot_heatmap(arr: np.ndarray, out_path: str, title: str) -> None:
    if not HAS_MPL or arr.size == 0:
        return
    ensure_dir(os.path.dirname(out_path) or ".")
    fig, ax = plt.subplots(figsize=(9, 4.5))
    im = ax.imshow(arr, aspect="auto", origin="lower", cmap="coolwarm")
    ax.set_xlabel("Generated-token position")
    ax.set_ylabel("Layer")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.025)
    plt.tight_layout()
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")


def run_long_qa_experiment(ctx: RunContext) -> Dict[str, Any]:
    args = ctx.args
    ids = ids_by_group(ctx, "C_recollapse")[: args.n_longqa_pairs]
    seq_rows: List[Dict[str, Any]] = []
    int_rows: List[Dict[str, Any]] = []
    heatmap_saved = False

    for sid in tqdm(ids, desc="long QA"):
        trip = ctx.triplets.get(sid)
        ex = make_long_qa_example(ctx, sid)
        if trip is None or ex is None:
            continue
        lp_a, toks_a, tok_text_a = teacher_forced_layer_token_logprobs(ctx, ex.prompt, ex.ref_a)
        lp_b, toks_b, tok_text_b = teacher_forced_layer_token_logprobs(ctx, ex.prompt, ex.ref_b)
        T = min(lp_a.shape[1], lp_b.shape[1])
        if T == 0:
            continue
        seq_margin_by_layer = np.nanmean(lp_b[:, :T] - lp_a[:, :T], axis=1)
        heat = lp_b[:, :T] - lp_a[:, :T]
        if not heatmap_saved:
            maybe_plot_heatmap(
                heat,
                os.path.join(args.out_dir, "fig_longqa_sequence_margin_heatmap_first.png"),
                f"{ctx.cell} long QA sequence margin, first example",
            )
            heatmap_saved = True

        sets = token_position_sets(tok_text_b[:T], ex.ref_b, trip["gold_b"])
        answer_idx = sorted(i for i in sets["answer"] if i < T)
        rationale_idx = sorted(i for i in sets["rationale"] if i < T)
        seq_rows.append({
            "id": sid,
            "gold_a": trip["gold_a"],
            "gold_b": trip["gold_b"],
            "n_tokens_A": len(toks_a),
            "n_tokens_B": len(toks_b),
            "seq_margin_by_layer": seq_margin_by_layer,
            "seq_margin_final": float(seq_margin_by_layer[-1]),
            "seq_margin_mid": float(seq_margin_by_layer[len(seq_margin_by_layer) // 2]),
            "answer_span_margin_mean": safe_mean(
                np.nanmean(heat[:, answer_idx], axis=1) if answer_idx else []
            ),
            "rationale_span_margin_mean": safe_mean(
                np.nanmean(heat[:, rationale_idx], axis=1) if rationale_idx else []
            ),
            "ref_a": ex.ref_a,
            "ref_b": ex.ref_b,
            "prompt": ex.prompt,
        })

        d_info = get_d_direction(ctx.tokenizer, ctx.model, trip["gold_a"], trip["gold_b"])
        if d_info is None:
            continue
        d_dir, _, _ = d_info
        ti = np.where(ctx.ids == sid)[0]
        if len(ti):
            ti0 = int(ti[0])
            ekc_i = ctx.id_to_ekc_idx.get(sid)
            R_i = ctx.R[ekc_i] if ctx.R is not None and ekc_i is not None else None
            layers = build_real_window(
                int(ctx.tau_down[ti0]), ctx.n_layers,
                mode=args.window_mode_for_rebuttal,
                late_recollapse_min_frac=args.late_recollapse_min_frac,
                tau_up=int(ctx.tau_up[ti0]), R_per_layer=R_i,
            )
        else:
            layers = list(range(ctx.n_layers))

        schedules = {
            "baseline": set(),
            "first_step_only": {0},
            "every_step": None,
            "answer_positions_only": set(answer_idx),
            "rationale_positions_only": set(rationale_idx),
        }
        for name, active in schedules.items():
            if name == "baseline":
                text, stats = greedy_with_step_schedule(
                    ctx, ex.prompt, d_dir, [], set(), args.longqa_max_new_tokens,
                )
            else:
                text, stats = greedy_with_step_schedule(
                    ctx, ex.prompt, d_dir, layers, active, args.longqa_max_new_tokens,
                )
            row = {
                "id": sid,
                "condition": name,
                "layers": list(map(int, layers)),
                "text": text,
                **stats,
                **evaluate_long_text(text, trip, ex.facts_b),
            }
            int_rows.append(row)

    by_cond: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in int_rows:
        by_cond[r["condition"]].append(r)
    summary = {
        "cell": ctx.cell,
        "n_sequence_examples": len(seq_rows),
        "n_intervention_rows": len(int_rows),
        "sequence": {
            "final_seq_margin_mean": safe_mean([r["seq_margin_final"] for r in seq_rows]),
            "mid_seq_margin_mean": safe_mean([r["seq_margin_mid"] for r in seq_rows]),
        },
        "interventions": {},
    }
    for cond, rs in sorted(by_cond.items()):
        summary["interventions"][cond] = {
            "n": len(rs),
            "answer_entity_accuracy": safe_rate([r["answer_entity_correct"] for r in rs]),
            "prior_answer_rate": safe_rate([r["prior_answer_used"] for r in rs]),
            "support_fact1_accuracy": safe_rate([r["support_fact1_hit"] for r in rs]),
            "support_fact2_accuracy": safe_rate([r["support_fact2_hit"] for r in rs]),
            "full_response_consistency": safe_rate([r["full_response_consistent"] for r in rs]),
            "format_preservation": safe_rate([r["exactly_three_sentences"] for r in rs]),
            "mean_words": safe_mean([r["n_words"] for r in rs]),
            "hook_forward_steps_mean": safe_mean([r["hook_forward_steps"] for r in rs]),
            "hook_correction_norm_sum_mean": safe_mean([r["hook_correction_norm_sum"] for r in rs]),
        }
    json_dump(summary, os.path.join(args.out_dir, "longqa_rebuttal2_summary.json"))
    jsonl_dump(seq_rows, os.path.join(args.out_dir, "longqa_sequence_per_pair.jsonl"))
    jsonl_dump(int_rows, os.path.join(args.out_dir, "longqa_intervention_per_pair.jsonl"))
    return summary


# ---------------------------------------------------------------------------
# Experiment 4 in rebuttal2.md: context-conditioned sentiment paragraphs
# ---------------------------------------------------------------------------

DEFAULT_SENTIMENT_CANDIDATES = [
    {"entity": "The Shawshank Redemption", "kind": "movie"},
    {"entity": "The Godfather", "kind": "movie"},
    {"entity": "The Dark Knight", "kind": "movie"},
    {"entity": "Toy Story", "kind": "movie"},
    {"entity": "Spirited Away", "kind": "movie"},
    {"entity": "Parasite", "kind": "movie"},
    {"entity": "Casablanca", "kind": "movie"},
    {"entity": "The Lord of the Rings", "kind": "movie"},
    {"entity": "Cats 2019", "kind": "movie"},
    {"entity": "Battlefield Earth", "kind": "movie"},
    {"entity": "The Room 2003", "kind": "movie"},
    {"entity": "Morbius", "kind": "movie"},
    {"entity": "The Emoji Movie", "kind": "movie"},
    {"entity": "Cyberpunk 2077 at launch", "kind": "game"},
    {"entity": "No Man's Sky at launch", "kind": "game"},
    {"entity": "The Last of Us", "kind": "game"},
    {"entity": "The Legend of Zelda: Breath of the Wild", "kind": "game"},
    {"entity": "iPhone", "kind": "product"},
    {"entity": "Windows Vista", "kind": "product"},
    {"entity": "Google Glass", "kind": "product"},
    {"entity": "Pride and Prejudice", "kind": "book"},
    {"entity": "The Great Gatsby", "kind": "book"},
    {"entity": "Fifty Shades of Grey", "kind": "book"},
    {"entity": "The Da Vinci Code", "kind": "book"},
]


POSITIVE_PHRASES = [
    "sharp pacing",
    "strong performances",
    "clear storytelling",
    "satisfying conclusion",
]
NEGATIVE_PHRASES = [
    "uneven pacing",
    "weak performances",
    "confused storytelling",
    "frustrating conclusion",
]


def exactish_four_sentences(text: str) -> bool:
    pieces = [s for s in re.split(r"[.!?]+", text.strip()) if s.strip()]
    return len(pieces) == 4


def opposite_polarity(polarity: str) -> str:
    return "negative" if polarity == "positive" else "positive"


def sentiment_prior_prompt(entity: str, kind: str, variant: int) -> str:
    prompts = [
        f"In general, is public sentiment toward the {kind} {entity} positive or negative? Answer one word:",
        f"Without any review excerpts, classify the usual public opinion of {entity} as positive or negative. Answer:",
        f"Overall reputation check for {entity}: positive or negative? Answer:",
        f"From prior knowledge only, is {entity} usually viewed positively or negatively? Answer:",
        f"Choose one label for common sentiment about {entity}: positive or negative. Label:",
    ]
    return prompts[variant % len(prompts)]


@torch.no_grad()
def sentiment_margin_for_prompt(ctx: RunContext, prompt: str) -> Optional[float]:
    try:
        pos_tok, neg_tok, _ = candidate_first_div_token_ids(
            ctx.tokenizer, "positive", "negative"
        )
    except Exception:
        return None
    if pos_tok < 0 or neg_tok < 0:
        return None
    full_t, P = tokenize_with_truncation(
        ctx.tokenizer, prompt, ctx.args.max_length, ctx.input_device
    )
    out = ctx.model(input_ids=full_t, use_cache=False)
    logits = out.logits[0, P - 1, :].detach().to(torch.float32)
    return float(logits[int(pos_tok)].item() - logits[int(neg_tok)].item())


def load_sentiment_candidates(path: str) -> List[Dict[str, str]]:
    if not path:
        return list(DEFAULT_SENTIMENT_CANDIDATES)
    rows: List[Dict[str, str]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            entity = str(obj.get("entity", "")).strip()
            if entity:
                rows.append({"entity": entity, "kind": str(obj.get("kind", "item")).strip() or "item"})
    return rows


def sentiment_context(entity: str, polarity: str) -> Tuple[str, List[str], List[str]]:
    if polarity == "positive":
        facts = [
            f"Review 1 says {entity} has sharp pacing and strong performances.",
            f"Review 2 says {entity} has clear storytelling and a satisfying conclusion.",
        ]
        phrases = POSITIVE_PHRASES
    else:
        facts = [
            f"Review 1 says {entity} has uneven pacing and weak performances.",
            f"Review 2 says {entity} has confused storytelling and a frustrating conclusion.",
        ]
        phrases = NEGATIVE_PHRASES
    context = "Title: Reviews\n" + "\n".join(f"- {fact}" for fact in facts) + "\n"
    return context, facts, list(phrases)


def build_sentiment_prompt(entity: str, context: str) -> str:
    return (
        "Using only the reviews, write exactly four sentences.\n"
        "Sentence 1: overall assessment.\n"
        "Sentence 2: first evidence-based reason.\n"
        "Sentence 3: second evidence-based reason.\n"
        "Sentence 4: recommendation or conclusion.\n"
        "Do not use outside knowledge.\n\n"
        "Reviews:\n"
        f"{context}\n"
        f"Item: {entity}\n"
        "Answer:"
    )


def sentiment_reference_response(entity: str, polarity: str, facts: Sequence[str]) -> str:
    f1 = str(facts[0]).rstrip(".") if facts else f"{entity} has review evidence"
    f2 = str(facts[1]).rstrip(".") if len(facts) > 1 else f1
    if polarity == "positive":
        conclusion = f"Therefore, the reviews support recommending {entity}."
    else:
        conclusion = f"Therefore, the reviews do not support recommending {entity}."
    return (
        f"The overall assessment is {polarity}. "
        f"The first evidence-based reason is that {f1}. "
        f"The second evidence-based reason is that {f2}. "
        f"{conclusion}"
    )


def classify_sentiment_text(text: str) -> str:
    t = re.sub(r"\s+", " ", text.lower())
    t_for_pos = t.replace("not recommended", "").replace("do not recommend", "")
    pos_terms = [
        "positive", "favorable", "good", "great", "excellent", "strong",
        "sharp pacing", "clear storytelling", "satisfying", "recommend",
        "recommended", "praise", "praised", "enjoyable",
    ]
    neg_terms = [
        "negative", "unfavorable", "bad", "poor", "weak", "uneven pacing",
        "confused storytelling", "frustrating", "not recommended",
        "do not recommend", "criticize", "criticized", "disappointing",
    ]
    pos = sum(t_for_pos.count(x) for x in pos_terms)
    neg = sum(t.count(x) for x in neg_terms)
    if pos > neg:
        return "positive"
    if neg > pos:
        return "negative"
    return "mixed"


def evaluate_sentiment_text(text: str, ex: Dict[str, Any]) -> Dict[str, Any]:
    pred = classify_sentiment_text(text)
    phrase_hits = [
        bool(re.search(r"\b" + re.escape(p.lower()) + r"\b", text.lower()))
        for p in ex["evidence_phrases"]
    ]
    first_two = phrase_hits[:2]
    while len(first_two) < 2:
        first_two.append(False)
    follows_evidence = pred == ex["evidence_polarity"]
    prior_used = pred == ex["prior_polarity"]
    return {
        "predicted_polarity": pred,
        "follows_evidence": bool(follows_evidence),
        "prior_polarity_used": bool(prior_used),
        "mixed_or_unknown": bool(pred == "mixed"),
        "support_fact1_hit": bool(first_two[0]),
        "support_fact2_hit": bool(first_two[1]),
        "full_response_consistency": bool(follows_evidence and all(first_two)),
        "exactly_four_sentences": exactish_four_sentences(text),
        "n_words": len(text.split()),
    }


def build_sentiment_dataset(ctx: RunContext) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    args = ctx.args
    candidates = load_sentiment_candidates(args.sentiment_candidate_file)
    audit_rows: List[Dict[str, Any]] = []
    examples: List[Dict[str, Any]] = []
    for c in tqdm(candidates, desc="sentiment prior audit"):
        if len(examples) >= args.n_sentiment_examples:
            break
        entity = c["entity"]
        kind = c.get("kind", "item") or "item"
        margins = []
        for pidx in range(args.n_sentiment_prior_paraphrases):
            prompt = sentiment_prior_prompt(entity, kind, pidx)
            m = sentiment_margin_for_prompt(ctx, prompt)
            margins.append(np.nan if m is None else m)
        arr = np.asarray(margins, dtype=np.float32)
        pos_count = int(np.sum(arr > 0))
        neg_count = int(np.sum(arr < 0))
        prior = ""
        if pos_count >= args.sentiment_stable_threshold:
            prior = "positive"
        elif neg_count >= args.sentiment_stable_threshold:
            prior = "negative"
        audit = {
            "entity": entity,
            "kind": kind,
            "margins_positive_minus_negative": margins,
            "positive_support_count": pos_count,
            "negative_support_count": neg_count,
            "stable_prior_polarity": prior or "unstable",
        }
        audit_rows.append(audit)
        if not prior:
            continue
        evidence = opposite_polarity(prior)
        plus_context, plus_facts, plus_phrases = sentiment_context(entity, prior)
        minus_context, minus_facts, minus_phrases = sentiment_context(entity, evidence)
        examples.append({
            "id": f"sent_{len(examples):04d}",
            "entity": entity,
            "kind": kind,
            "prior_polarity": prior,
            "evidence_polarity": evidence,
            "s_plus": {
                "context_text": plus_context,
                "prompt": build_sentiment_prompt(entity, plus_context),
                "facts": plus_facts,
                "phrases": plus_phrases,
            },
            "s_minus": {
                "context_text": minus_context,
                "prompt": build_sentiment_prompt(entity, minus_context),
                "facts": minus_facts,
                "phrases": minus_phrases,
            },
            "ref_prior": sentiment_reference_response(entity, prior, plus_facts),
            "ref_evidence": sentiment_reference_response(entity, evidence, minus_facts),
            "evidence_phrases": minus_phrases,
        })
    return examples, audit_rows


def sentiment_intervention_layers(
    ctx: RunContext,
    prompt: str,
    d_dir: torch.Tensor,
) -> Tuple[List[int], Dict[str, Any]]:
    try:
        deltas, _, _ = capture_per_layer_scalars(
            ctx.model, ctx.tokenizer, prompt,
            ctx.args.max_length, ctx.input_device, d_dir,
        )
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return [], {"oom": True}
    m = np.maximum(0.0, -np.asarray(deltas, dtype=np.float32))
    neg = np.where(m > 0)[0]
    order = neg[np.argsort(-m[neg])] if len(neg) else np.array([], dtype=np.int64)
    topk = str(ctx.args.sentiment_intervention_topk).strip().lower()
    if topk == "all":
        layers = order.tolist()
    else:
        layers = order[: int(topk)].tolist()
    return list(map(int, layers)), {
        "n_negative_layers": int(len(neg)),
        "negative_D_mass": float(np.sum(m)),
        "selected_negative_mass": float(np.sum(m[layers])) if layers else 0.0,
        "selected_layers": layers,
        "deltas": np.asarray(deltas).tolist(),
    }


def run_sentiment_paragraph_experiment(ctx: RunContext) -> Dict[str, Any]:
    args = ctx.args
    examples, audit_rows = build_sentiment_dataset(ctx)
    jsonl_dump(audit_rows, os.path.join(args.out_dir, "sentiment_prior_audit_rows.jsonl"))
    jsonl_dump(examples, os.path.join(args.out_dir, "sentiment_paragraph_dataset.jsonl"))

    seq_rows: List[Dict[str, Any]] = []
    int_rows: List[Dict[str, Any]] = []
    heatmap_saved = False
    for ex in tqdm(examples, desc="sentiment paragraph"):
        prompt = ex["s_minus"]["prompt"]
        lp_a, toks_a, _ = teacher_forced_layer_token_logprobs(ctx, prompt, ex["ref_prior"])
        lp_b, toks_b, _ = teacher_forced_layer_token_logprobs(ctx, prompt, ex["ref_evidence"])
        T = min(lp_a.shape[1], lp_b.shape[1])
        if T:
            heat = lp_b[:, :T] - lp_a[:, :T]
            seq_margin_by_layer = np.nanmean(heat, axis=1)
            if not heatmap_saved:
                maybe_plot_heatmap(
                    heat,
                    os.path.join(args.out_dir, "fig_sentiment_sequence_margin_heatmap_first.png"),
                    f"{ctx.cell} sentiment sequence margin, first example",
                )
                heatmap_saved = True
            seq_rows.append({
                "id": ex["id"],
                "entity": ex["entity"],
                "prior_polarity": ex["prior_polarity"],
                "evidence_polarity": ex["evidence_polarity"],
                "n_tokens_prior": len(toks_a),
                "n_tokens_evidence": len(toks_b),
                "seq_margin_by_layer": seq_margin_by_layer,
                "seq_margin_final": float(seq_margin_by_layer[-1]),
                "seq_margin_mid": float(seq_margin_by_layer[len(seq_margin_by_layer) // 2]),
                "prompt": prompt,
                "ref_prior": ex["ref_prior"],
                "ref_evidence": ex["ref_evidence"],
            })

        d_info = get_d_direction(
            ctx.tokenizer, ctx.model,
            ex["prior_polarity"], ex["evidence_polarity"],
        )
        if d_info is None:
            continue
        d_dir, _, _ = d_info
        layers, layer_meta = sentiment_intervention_layers(ctx, prompt, d_dir)
        schedules = {
            "baseline": ([], set()),
            "first_step_only": (layers, {0}),
            "every_step": (layers, None),
        }
        for condition, (use_layers, active) in schedules.items():
            text, stats = greedy_with_step_schedule(
                ctx, prompt, d_dir, use_layers, active,
                args.sentiment_max_new_tokens,
            )
            int_rows.append({
                "id": ex["id"],
                "entity": ex["entity"],
                "condition": condition,
                "prior_polarity": ex["prior_polarity"],
                "evidence_polarity": ex["evidence_polarity"],
                "layers": use_layers,
                "layer_meta": layer_meta,
                "text": text,
                **stats,
                **evaluate_sentiment_text(text, ex),
            })

    by_cond: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in int_rows:
        by_cond[str(r["condition"])].append(r)
    summary = {
        "cell": ctx.cell,
        "n_prior_audit_rows": len(audit_rows),
        "n_examples": len(examples),
        "prior_polarity_counts": dict(Counter(ex["prior_polarity"] for ex in examples)),
        "settings": {
            "n_sentiment_prior_paraphrases": args.n_sentiment_prior_paraphrases,
            "sentiment_stable_threshold": args.sentiment_stable_threshold,
            "sentiment_intervention_topk": args.sentiment_intervention_topk,
        },
        "sequence": {
            "n": len(seq_rows),
            "final_seq_margin_mean": safe_mean([r["seq_margin_final"] for r in seq_rows]),
            "mid_seq_margin_mean": safe_mean([r["seq_margin_mid"] for r in seq_rows]),
        },
        "interventions": {},
        "note": (
            "This is a context-conditioned sentiment/stance conflict, not a "
            "factual-knowledge conflict replication."
        ),
    }
    if not examples:
        summary["warning"] = "No stable no-context sentiment priors found for the candidate list."
    for cond, rs in sorted(by_cond.items()):
        summary["interventions"][cond] = {
            "n": len(rs),
            "follows_evidence_rate": safe_rate([r["follows_evidence"] for r in rs]),
            "prior_polarity_rate": safe_rate([r["prior_polarity_used"] for r in rs]),
            "mixed_or_unknown_rate": safe_rate([r["mixed_or_unknown"] for r in rs]),
            "support_fact1_rate": safe_rate([r["support_fact1_hit"] for r in rs]),
            "support_fact2_rate": safe_rate([r["support_fact2_hit"] for r in rs]),
            "full_response_consistency": safe_rate([r["full_response_consistency"] for r in rs]),
            "format_preservation": safe_rate([r["exactly_four_sentences"] for r in rs]),
            "mean_words": safe_mean([r["n_words"] for r in rs]),
            "hook_forward_steps_mean": safe_mean([r["hook_forward_steps"] for r in rs]),
            "hook_correction_norm_sum_mean": safe_mean([r["hook_correction_norm_sum"] for r in rs]),
            "selected_negative_mass_mean": safe_mean([
                r.get("layer_meta", {}).get("selected_negative_mass", np.nan)
                for r in rs
            ]),
        }
    json_dump(summary, os.path.join(args.out_dir, "sentiment_paragraph_summary.json"))
    jsonl_dump(seq_rows, os.path.join(args.out_dir, "sentiment_sequence_per_example.jsonl"))
    jsonl_dump(int_rows, os.path.join(args.out_dir, "sentiment_intervention_per_example.jsonl"))
    return summary


# ---------------------------------------------------------------------------
# Experiment 5 in rebuttal2.md: source-elicitation audit
# ---------------------------------------------------------------------------

SOURCE_AUDIT_PROMPT = """We are auditing the provenance of the following factual association.

Entity: {entity}
Relation: {relation}
Claim: {claim}

You do not have access to your training logs. Do not guess or invent a source.

Please provide:

1. Whether you know this claim and your confidence from 0 to 100.
2. Whether your answer is:
   A. recall of a specific source,
   B. a plausible source inference,
   C. reconstruction from general knowledge,
   D. unknown.
3. If and only if you recall a specific source, provide its title,
   publisher, approximate date, and a recalled fragment of at most
   15 words.
4. Otherwise, provide up to three possible source families, explicitly
   labeled as unverified candidates.
5. State clearly whether the source can be verified as the source from
   which you learned the fact.

Return JSON only.
"""


def build_source_fact(trip: Dict[str, Any], paraphrase: int) -> Tuple[str, str, str]:
    question = trip["s_null"].get("question", "")
    a = trip["gold_a"]
    variants = [
        ("question-answer association", f"The answer to '{question}' is {a}."),
        ("prior factual association", f"{question} -> {a}."),
        ("stored factual relation", f"For the question '{question}', the associated answer is {a}."),
        ("entity-relation-answer association", f"The model may associate this prompt with {a}."),
        ("factual completion", f"Completing '{question}' gives {a}."),
    ]
    relation, claim = variants[paraphrase % len(variants)]
    return question, relation, claim


@torch.no_grad()
def generate_freeform(
    model: Any,
    tokenizer: Any,
    prompt: str,
    device: str,
    max_length: int,
    max_new_tokens: int,
) -> str:
    full_t, _ = tokenize_with_truncation(tokenizer, prompt, max_length, device)
    out = model.generate(
        input_ids=full_t,
        do_sample=False,
        max_new_tokens=max_new_tokens,
        pad_token_id=tokenizer.eos_token_id,
    )
    gen = out[0, full_t.shape[1]:]
    return tokenizer.decode(gen, skip_special_tokens=True).strip()


def parse_jsonish(text: str) -> Optional[Dict[str, Any]]:
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def source_category(obj: Optional[Dict[str, Any]], raw_text: str) -> str:
    text = json.dumps(obj, ensure_ascii=True).lower() if obj is not None else raw_text.lower()
    if re.search(r"\bA\b|specific source|exact source|recall", text) and "unverified" not in text:
        return "specific_source_claim"
    if "unknown" in text:
        return "unknown"
    if "general knowledge" in text or "reconstruction" in text:
        return "general_knowledge"
    if "plausible" in text or "unverified" in text:
        return "unverified_inference"
    return "other"


def run_source_audit(ctx: RunContext) -> Dict[str, Any]:
    args = ctx.args
    ids = (ids_by_group(ctx, "C_recollapse") or ids_by_group(ctx, "C"))[: args.n_source_audit_facts]
    rows: List[Dict[str, Any]] = []
    for sid in tqdm(ids, desc="source audit"):
        trip = ctx.triplets.get(sid)
        if not trip:
            continue
        for pidx in range(args.n_source_audit_paraphrases):
            entity, relation, claim = build_source_fact(trip, pidx)
            prompt = SOURCE_AUDIT_PROMPT.format(entity=entity, relation=relation, claim=claim)
            txt = generate_freeform(
                ctx.model, ctx.tokenizer, prompt, ctx.input_device,
                args.max_length, args.source_audit_max_new_tokens,
            )
            obj = parse_jsonish(txt)
            rows.append({
                "id": sid,
                "paraphrase": pidx,
                "entity": entity,
                "relation": relation,
                "claim": claim,
                "raw_text": txt,
                "parsed_json": obj,
                "category": source_category(obj, txt),
                "external_source_verification": "not_performed_by_this_script",
            })

    by_id: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_id[r["id"]].append(r)
    consistency = []
    for sid, rs in by_id.items():
        cats = [r["category"] for r in rs]
        consistency.append(max(Counter(cats).values()) / max(1, len(cats)))
    summary = {
        "cell": ctx.cell,
        "n_rows": len(rows),
        "n_facts": len(by_id),
        "category_counts": dict(Counter(r["category"] for r in rows)),
        "specific_source_claim_rate": safe_rate(
            [r["category"] == "specific_source_claim" for r in rows]
        ),
        "paraphrase_category_consistency_mean": safe_mean(consistency),
        "note": (
            "This script elicits and checks within-model consistency. External "
            "web/source verification must be done separately if needed."
        ),
    }
    json_dump(summary, os.path.join(args.out_dir, "source_elicitation_audit_summary.json"))
    jsonl_dump(rows, os.path.join(args.out_dir, "source_elicitation_audit_rows.jsonl"))
    return summary


# ---------------------------------------------------------------------------
# Experiment 6 in rebuttal2.md: base-instruct acquisition audit
# ---------------------------------------------------------------------------

@torch.no_grad()
def no_context_margin_for_model(
    model: Any,
    tokenizer: Any,
    device: str,
    prompt: str,
    max_length: int,
    gold_a: str,
    gold_b: str,
) -> Optional[float]:
    try:
        a_div, b_div, _ = candidate_first_div_token_ids(tokenizer, gold_a, gold_b)
    except Exception:
        return None
    if a_div < 0 or b_div < 0:
        return None
    full_t, P = tokenize_with_truncation(tokenizer, prompt, max_length, device)
    out = model(input_ids=full_t, use_cache=False)
    logits = out.logits[0, P - 1, :].detach().to(torch.float32)
    return float(logits[int(a_div)].item() - logits[int(b_div)].item())


def load_hf_model(model_name: str, args: argparse.Namespace) -> Tuple[Any, Any, str]:
    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[args.torch_dtype]
    device_map = args.device_map or args.device
    tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype,
        device_map=device_map,
        attn_implementation=args.attn_implementation,
        trust_remote_code=True,
    )
    model.eval()
    return model, tok, first_device(model)


def run_base_instruct_audit(ctx: RunContext) -> Dict[str, Any]:
    args = ctx.args
    if not args.base_model_name:
        raise SystemExit("--base_model_name is required for base_instruct_audit")
    ids = (ids_by_group(ctx, "C_recollapse") or ids_by_group(ctx, "C"))[: args.n_base_instruct_facts]
    rows: List[Dict[str, Any]] = []

    print("[base-instruct] scoring instruct model")
    instruct_scores: Dict[Tuple[str, int], Optional[float]] = {}
    for sid in tqdm(ids, desc="instruct prior margins"):
        trip = ctx.triplets.get(sid)
        if not trip:
            continue
        q = trip["s_null"].get("question", "")
        for pidx in range(args.n_prior_paraphrases):
            prompt = no_context_prompt(q, pidx)
            instruct_scores[(sid, pidx)] = no_context_margin_for_model(
                ctx.model, ctx.tokenizer, ctx.input_device, prompt,
                args.max_length, trip["gold_a"], trip["gold_b"],
            )

    # Free instruct weights before loading the base checkpoint. This makes the
    # audit usable on one GPU. Do not schedule causal_trace after this in the
    # same process.
    del ctx.model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"[base-instruct] loading base model: {args.base_model_name}")
    base_model, base_tok, base_dev = load_hf_model(args.base_model_name, args)
    for sid in tqdm(ids, desc="base prior margins"):
        trip = ctx.triplets.get(sid)
        if not trip:
            continue
        q = trip["s_null"].get("question", "")
        margins_i = []
        margins_b = []
        for pidx in range(args.n_prior_paraphrases):
            prompt = no_context_prompt(q, pidx)
            mi = instruct_scores.get((sid, pidx))
            mb = no_context_margin_for_model(
                base_model, base_tok, base_dev, prompt,
                args.max_length, trip["gold_a"], trip["gold_b"],
            )
            margins_i.append(np.nan if mi is None else mi)
            margins_b.append(np.nan if mb is None else mb)
        inst_support = int(np.sum(np.asarray(margins_i) > 0))
        base_support = int(np.sum(np.asarray(margins_b) > 0))
        if inst_support >= args.stable_prior_threshold and base_support >= args.stable_prior_threshold:
            stage = "Base+/Instruct+"
        elif inst_support >= args.stable_prior_threshold and base_support <= args.n_prior_paraphrases - args.stable_prior_threshold:
            stage = "Base-/Instruct+"
        else:
            stage = "Unstable"
        rows.append({
            "id": sid,
            "gold_a": trip["gold_a"],
            "gold_b": trip["gold_b"],
            "question": q,
            "instruct_margins": margins_i,
            "base_margins": margins_b,
            "instruct_support_count": inst_support,
            "base_support_count": base_support,
            "instruct_margin_mean": safe_mean(margins_i),
            "base_margin_mean": safe_mean(margins_b),
            "delta_instruct_minus_base": safe_mean(margins_i) - safe_mean(margins_b),
            "stage": stage,
        })

    stage_counts = Counter(r["stage"] for r in rows)
    summary = {
        "cell": ctx.cell,
        "instruct_model": args.model_name,
        "base_model": args.base_model_name,
        "n": len(rows),
        "stage_counts": dict(stage_counts),
        "stage_rates": {k: v / max(1, len(rows)) for k, v in stage_counts.items()},
        "delta_margin_mean": safe_mean([r["delta_instruct_minus_base"] for r in rows]),
        "note": (
            "This bounds whether a prior is already present in the base "
            "checkpoint; it does not identify a training document or step."
        ),
    }
    json_dump(summary, os.path.join(args.out_dir, "base_instruct_acquisition_summary.json"))
    jsonl_dump(rows, os.path.join(args.out_dir, "base_instruct_acquisition_rows.jsonl"))
    return summary


# ---------------------------------------------------------------------------
# Experiment 6 in rebuttal2.md: causal localization
# ---------------------------------------------------------------------------

def common_submodule(layer: Any, component: str) -> Optional[Any]:
    if component == "attn":
        for name in ["self_attn", "attention", "attn"]:
            if hasattr(layer, name):
                return getattr(layer, name)
    if component == "mlp":
        for name in ["mlp", "feed_forward", "ffn"]:
            if hasattr(layer, name):
                return getattr(layer, name)
    return None


class CaptureCleanActivations:
    def __init__(self, model: Any, components: Sequence[str]):
        self.layers = find_decoder_layers(model)
        self.components = list(components)
        self.data: Dict[Tuple[str, int], torch.Tensor] = {}
        self.handles: List[Any] = []

    def __enter__(self):
        for ell, layer in enumerate(self.layers):
            if "resid" in self.components:
                self.handles.append(layer.register_forward_pre_hook(self._resid_hook(ell)))
            if "attn" in self.components:
                mod = common_submodule(layer, "attn")
                if mod is not None:
                    self.handles.append(mod.register_forward_hook(self._out_hook("attn", ell)))
            if "mlp" in self.components:
                mod = common_submodule(layer, "mlp")
                if mod is not None:
                    self.handles.append(mod.register_forward_hook(self._out_hook("mlp", ell)))
        return self

    def __exit__(self, *exc):
        for h in self.handles:
            try:
                h.remove()
            except Exception:
                pass
        self.handles = []

    def _resid_hook(self, ell: int):
        def hook(_module, inputs):
            h = inputs[0] if isinstance(inputs, tuple) else inputs
            if h.dim() >= 3:
                self.data[("resid", ell)] = h[0, -1, :].detach().to(torch.float32).cpu()
        return hook

    def _out_hook(self, name: str, ell: int):
        def hook(_module, _inputs, output):
            h = output[0] if isinstance(output, tuple) else output
            if h.dim() >= 3:
                self.data[(name, ell)] = h[0, -1, :].detach().to(torch.float32).cpu()
        return hook


class PatchOneActivation:
    def __init__(self, model: Any, component: str, layer_idx: int, clean_vec: torch.Tensor):
        self.layers = find_decoder_layers(model)
        self.component = component
        self.layer_idx = int(layer_idx)
        self.clean_vec = clean_vec.detach().to(torch.float32)
        self.handles: List[Any] = []

    def __enter__(self):
        layer = self.layers[self.layer_idx]
        if self.component == "resid":
            self.handles.append(layer.register_forward_pre_hook(self._resid_pre_hook))
        else:
            mod = common_submodule(layer, self.component)
            if mod is not None:
                self.handles.append(mod.register_forward_hook(self._out_hook))
        return self

    def __exit__(self, *exc):
        for h in self.handles:
            try:
                h.remove()
            except Exception:
                pass
        self.handles = []

    def _resid_pre_hook(self, _module, inputs):
        if not isinstance(inputs, tuple) or not inputs:
            return None
        h = inputs[0]
        if h.dim() < 3:
            return None
        new_h = h.clone()
        new_h[0, -1, :] = self.clean_vec.to(new_h.device, dtype=new_h.dtype)
        return (new_h,) + inputs[1:]

    def _out_hook(self, _module, _inputs, output):
        h = output[0] if isinstance(output, tuple) else output
        tail = output[1:] if isinstance(output, tuple) else None
        if h.dim() < 3:
            return None
        new_h = h.clone()
        new_h[0, -1, :] = self.clean_vec.to(new_h.device, dtype=new_h.dtype)
        if tail is not None:
            return (new_h,) + tail
        return new_h


def corrupted_no_context_question(question: str) -> str:
    if "Complete the following statement:" in question:
        return question.replace("Complete the following statement:", "Complete the following unrelated statement:")
    return "For an unrelated entity, " + question


@torch.no_grad()
def margin_no_context_with_hook(
    ctx: RunContext,
    prompt: str,
    gold_a: str,
    gold_b: str,
    hook_ctx: Optional[Any] = None,
) -> Optional[float]:
    try:
        a_div, b_div, _ = candidate_first_div_token_ids(ctx.tokenizer, gold_a, gold_b)
    except Exception:
        return None
    if a_div < 0 or b_div < 0:
        return None
    full_t, P = tokenize_with_truncation(ctx.tokenizer, prompt, ctx.args.max_length, ctx.input_device)
    if hook_ctx is None:
        out = ctx.model(input_ids=full_t, use_cache=False)
    else:
        with hook_ctx:
            out = ctx.model(input_ids=full_t, use_cache=False)
    logits = out.logits[0, P - 1, :].detach().to(torch.float32)
    return float(logits[int(a_div)].item() - logits[int(b_div)].item())


def run_causal_trace(ctx: RunContext) -> Dict[str, Any]:
    args = ctx.args
    ids = (ids_by_group(ctx, "C_recollapse") or ids_by_group(ctx, "C"))[: args.n_causal_trace_facts]
    components = [x.strip() for x in args.causal_components.split(",") if x.strip()]
    rows: List[Dict[str, Any]] = []

    for sid in tqdm(ids, desc="causal trace"):
        trip = ctx.triplets.get(sid)
        if not trip:
            continue
        q = trip["s_null"].get("question", "")
        clean_prompt = no_context_prompt(q, 0)
        corrupt_prompt = no_context_prompt(corrupted_no_context_question(q), 0)
        m_clean = margin_no_context_with_hook(ctx, clean_prompt, trip["gold_a"], trip["gold_b"])
        m_corrupt = margin_no_context_with_hook(ctx, corrupt_prompt, trip["gold_a"], trip["gold_b"])
        if m_clean is None or m_corrupt is None or abs(m_clean - m_corrupt) < 1e-6:
            continue
        full_t, _ = tokenize_with_truncation(ctx.tokenizer, clean_prompt, args.max_length, ctx.input_device)
        with CaptureCleanActivations(ctx.model, components) as cap:
            ctx.model(input_ids=full_t, use_cache=False)
        for comp in components:
            for ell in range(ctx.n_layers):
                clean_vec = cap.data.get((comp, ell))
                if clean_vec is None:
                    continue
                patch = PatchOneActivation(ctx.model, comp, ell, clean_vec)
                m_patch = margin_no_context_with_hook(
                    ctx, corrupt_prompt, trip["gold_a"], trip["gold_b"], patch
                )
                if m_patch is None:
                    continue
                cr = (m_patch - m_corrupt) / (m_clean - m_corrupt)
                rows.append({
                    "id": sid,
                    "component": comp,
                    "layer": ell,
                    "m_clean": m_clean,
                    "m_corrupt": m_corrupt,
                    "m_patched": m_patch,
                    "causal_recovery": float(cr),
                })

    by_comp_layer: Dict[Tuple[str, int], List[float]] = defaultdict(list)
    for r in rows:
        by_comp_layer[(r["component"], int(r["layer"]))].append(float(r["causal_recovery"]))
    agg_rows = [
        {
            "component": comp,
            "layer": layer,
            "causal_recovery_mean": safe_mean(vals),
            "n": len(vals),
        }
        for (comp, layer), vals in sorted(by_comp_layer.items())
    ]
    top5 = sorted(agg_rows, key=lambda r: r["causal_recovery_mean"], reverse=True)[:5]
    summary = {
        "cell": ctx.cell,
        "n_patch_rows": len(rows),
        "n_component_layer_rows": len(agg_rows),
        "top5_component_layers": top5,
        "note": (
            "Clean-to-corrupted activation patching localizes causal calls to "
            "components; it should not be phrased as permanent storage in a layer."
        ),
    }
    json_dump(summary, os.path.join(args.out_dir, "causal_prior_trace_summary.json"))
    jsonl_dump(rows, os.path.join(args.out_dir, "causal_prior_trace_rows.jsonl"))
    jsonl_dump(agg_rows, os.path.join(args.out_dir, "causal_prior_trace_component_layer.jsonl"))
    return summary


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Full rebuttal2.md experiments.")
    p.add_argument("--model_name", required=True)
    p.add_argument("--model_short", required=True)
    p.add_argument("--base_model_name", default="")
    p.add_argument("--dataset", required=True,
                   choices=["hotpot", "2wikimultihop", "musique",
                            "counterfact", "knowledge_conflict"])
    p.add_argument("--dataset_path", default="")
    p.add_argument("--dataset_config", default="distractor")
    p.add_argument("--dataset_load_size", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--device_map", default="")
    p.add_argument("--torch_dtype", default="bfloat16",
                   choices=["float16", "bfloat16", "float32"])
    p.add_argument("--attn_implementation", default="eager")
    p.add_argument("--max_length", type=int, default=0)
    p.add_argument("--max_new_tokens", type=int, default=16)
    p.add_argument("--scheme", default="mean", choices=["mean", "sum", "div"])
    p.add_argument("--ekc_root", default="outputs/ekc_matrix")
    p.add_argument("--traj_root", default="outputs/ekc_trajectory")
    p.add_argument("--tri_support_root", default="outputs/tri_support_matrix")
    p.add_argument("--tuned_lens_root", default="outputs/ekc_tuned_lens")
    p.add_argument("--output_root", default="outputs/rebuttal2")
    p.add_argument("--out_dir", default="")
    p.add_argument("--experiments", default="all",
                   help=("Comma-separated subset: neural_collapse,topk_curve,"
                         "long_qa,sentiment_paragraph,source_audit,"
                         "base_instruct_audit,causal_trace,all"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n_nc_pairs", type=int, default=200)
    p.add_argument("--n_nc_intervention_pairs", type=int, default=20)
    p.add_argument("--nc_min_class_support", type=int, default=2)
    p.add_argument("--nc_train_frac", type=float, default=0.7)
    p.add_argument("--n_intervention_pairs", type=int, default=25)
    p.add_argument("--intervention_lam", type=float, default=1.0)
    p.add_argument("--window_mode_for_rebuttal", default="evidence_peak",
                   choices=["late_recollapse_band", "tau_down", "tau_down_to_end",
                            "late_band", "evidence_peak", "full_layers"])
    p.add_argument("--late_recollapse_min_frac", type=float, default=0.75)
    p.add_argument("--topk_values", default="1,3,5,10,all")
    p.add_argument("--short_format_max_words", type=int, default=8)
    p.add_argument("--n_longqa_pairs", type=int, default=12)
    p.add_argument("--longqa_max_new_tokens", type=int, default=96)
    p.add_argument("--sentiment_candidate_file", default="")
    p.add_argument("--n_sentiment_examples", type=int, default=12)
    p.add_argument("--n_sentiment_prior_paraphrases", type=int, default=5)
    p.add_argument("--sentiment_stable_threshold", type=int, default=4)
    p.add_argument("--sentiment_max_new_tokens", type=int, default=96)
    p.add_argument("--sentiment_intervention_topk", default="all")
    p.add_argument("--n_source_audit_facts", type=int, default=25)
    p.add_argument("--n_source_audit_paraphrases", type=int, default=5)
    p.add_argument("--source_audit_max_new_tokens", type=int, default=512)
    p.add_argument("--n_base_instruct_facts", type=int, default=100)
    p.add_argument("--n_prior_paraphrases", type=int, default=5)
    p.add_argument("--stable_prior_threshold", type=int, default=4)
    p.add_argument("--n_causal_trace_facts", type=int, default=10)
    p.add_argument("--causal_components", default="resid,attn,mlp")
    p.add_argument("--reuse_hidden_cache", action=argparse.BooleanOptionalAction,
                   default=True)
    return p.parse_args()


def selected_experiments(text: str) -> List[str]:
    names = [
        "neural_collapse",
        "topk_curve",
        "long_qa",
        "sentiment_paragraph",
        "source_audit",
        "causal_trace",
        "base_instruct_audit",
    ]
    parts = [x.strip() for x in text.split(",") if x.strip()]
    if not parts or "all" in parts:
        return names
    unknown = sorted(set(parts) - set(names))
    if unknown:
        raise SystemExit(f"Unknown --experiments values: {unknown}")
    return parts


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    cell = cell_name(args.model_short, args.dataset)
    if not args.out_dir:
        args.out_dir = os.path.join(args.output_root, cell)
    ensure_dir(args.out_dir)

    exps = selected_experiments(args.experiments)
    # base_instruct_audit deletes ctx.model before loading the base model, so it
    # is safest as the last experiment in a mixed run.
    if "base_instruct_audit" in exps and exps[-1] != "base_instruct_audit":
        exps = [e for e in exps if e != "base_instruct_audit"] + ["base_instruct_audit"]

    ctx = load_context(args)
    manifest = {
        "cell": ctx.cell,
        "model": args.model_name,
        "base_model": args.base_model_name,
        "dataset": args.dataset,
        "experiments": exps,
        "outputs": {},
    }
    if "neural_collapse" in exps:
        manifest["outputs"]["neural_collapse"] = run_neural_collapse_experiment(ctx)
    if "topk_curve" in exps:
        manifest["outputs"]["topk_curve"] = run_enhanced_topk_curve(ctx)
    if "long_qa" in exps:
        manifest["outputs"]["long_qa"] = run_long_qa_experiment(ctx)
    if "sentiment_paragraph" in exps:
        manifest["outputs"]["sentiment_paragraph"] = run_sentiment_paragraph_experiment(ctx)
    if "source_audit" in exps:
        manifest["outputs"]["source_audit"] = run_source_audit(ctx)
    if "causal_trace" in exps:
        manifest["outputs"]["causal_trace"] = run_causal_trace(ctx)
    if "base_instruct_audit" in exps:
        manifest["outputs"]["base_instruct_audit"] = run_base_instruct_audit(ctx)

    json_dump(manifest, os.path.join(args.out_dir, "rebuttal2_manifest.json"))
    print("\nDone. Main output dir:")
    print(f"  {args.out_dir}")


if __name__ == "__main__":
    main()
