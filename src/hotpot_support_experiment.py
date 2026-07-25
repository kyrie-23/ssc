"""
HotpotQA distractor + supporting-facts mechanism study.

Phases implemented in one script:
  1) Stabilize Off-Support Trap with larger sample size and bootstrap CIs.
  2) Split off-support localization into distractor vs generated-history.
  3) Standardized dual interventions and mechanism-linked analysis.

Core setup:
  - Dataset: hotpot_qa / distractor / validation
  - Model: single model (default Qwen2.5-7B-Instruct)
  - Label: correct vs incorrect (EM after normalization)
  - Evidence: ONLY gold supporting-fact sentences

Features:
  - rho_sup: support lookback ratio
  - IPR_sup: support-token localization
  - IPR_dist: distractor-token localization
  - IPR_gen: generated-history localization
  - IPR_off: localization over off-support (distractor + generated-history)

Scores:
  - SFS = z(rho_sup) + z(IPR_sup)
  - OTS = z(1-rho_sup) + z(IPR_off)
  - DTS = z(1-rho_sup) + z(IPR_dist)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import string
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from datasets import load_dataset
from scipy.stats import mannwhitneyu, ttest_ind
from sklearn.metrics import roc_auc_score
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    import matplotlib.pyplot as plt

    HAS_MPL = True
except Exception:
    HAS_MPL = False

EPS = 1e-12


@dataclass
class HotpotSample:
    sample_id: str
    question: str
    answer: str
    prompt: str
    prompt_support_spans: List[Tuple[int, int]]
    response: str
    correct: int
    confidence: float
    entropy: float
    rho_sup: float
    ipr_sup: float
    ipr_dist_same: float
    ipr_dist_cross: float
    ipr_dist: float
    ipr_gen: float
    ipr_off: float
    one_minus_rho_sup: float
    sfs: float
    ots: float
    dts: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="HotpotQA support/off-support mechanism experiments")
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument(
        "--torch_dtype",
        type=str,
        default="bfloat16",
        choices=["float16", "bfloat16", "float32"],
    )
    parser.add_argument("--max_length", type=int, default=2048)
    parser.add_argument("--max_new_tokens", type=int, default=48)
    parser.add_argument("--sample_size", type=int, default=2000)
    parser.add_argument(
        "--dataset_config",
        type=str,
        default="distractor",
        choices=["distractor", "fullwiki"],
        help="HotpotQA setting for main experiments.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--short_answer_max_words", type=int, default=5)

    parser.add_argument("--high_conf_top_percent", type=float, default=20.0)
    parser.add_argument("--high_conf_threshold", type=float, default=0.8)
    parser.add_argument(
        "--high_conf_top_percent_list",
        type=str,
        default="20,30,40",
        help="Sensitivity cutoffs for top-percent confidence subsets.",
    )
    parser.add_argument("--bootstrap_iters", type=int, default=1000)
    parser.add_argument(
        "--run_external_validation",
        action="store_true",
        help="Run a minimal external-setting validation.",
    )
    parser.add_argument(
        "--external_dataset_config",
        type=str,
        default="fullwiki",
        choices=["distractor", "fullwiki"],
        help="External setting for minimal validation.",
    )
    parser.add_argument("--external_sample_size", type=int, default=800)

    parser.add_argument(
        "--run_intervention",
        action="store_true",
        help="Run one support-bias intervention pass.",
    )
    parser.add_argument(
        "--support_bias_tag",
        type=str,
        default="[SUPPORT]",
        help="Marker used to bias attention toward support evidence via prompt highlighting.",
    )
    parser.add_argument(
        "--distractor_suppression_tag",
        type=str,
        default="[DISTRACTOR]",
        help="Marker used for distractor suppression prompt variant.",
    )
    parser.add_argument("--output_dir", type=str, default="outputs/hotpot_stip")
    parser.add_argument("--skip_plots", action="store_true")
    # ── cross-dataset / cross-model flags ─────────────────────────────────────
    parser.add_argument(
        "--dataset",
        type=str,
        default="hotpot",
        choices=["hotpot", "2wikimultihop", "musique",
                 "counterfact", "knowledge_conflict"],
        help="QA/conflict dataset to use (default: hotpot).",
    )
    parser.add_argument(
        "--dataset_path",
        type=str,
        default="",
        help="Optional local path to a HuggingFace save_to_disk cache for the dataset.",
    )
    parser.add_argument("--run_tri_support", action="store_true")
    parser.add_argument("--run_length_scan", action="store_true")
    parser.add_argument(
        "--length_grid",
        type=str,
        default="32,64,128,256,512",
        help="Token budgets for support-length scan.",
    )
    parser.add_argument(
        "--density_grid",
        type=str,
        default="high,medium,low",
        help="Evidence density grid.",
    )
    parser.add_argument(
        "--position_grid",
        type=str,
        default="front,middle,end",
        help="Evidence position grid.",
    )
    parser.add_argument("--run_head_ablation", action="store_true")
    parser.add_argument("--retrieval_top_heads", type=int, default=8)
    parser.add_argument("--run_mlp_intervention", action="store_true")
    parser.add_argument(
        "--mlp_layers",
        type=str,
        default="",
        help="Comma-separated layer indices for MLP intervention; empty means last third.",
    )
    parser.add_argument("--mlp_top_dims", type=int, default=128)
    parser.add_argument("--intervention_sample_size", type=int, default=256)
    parser.add_argument(
        "--run_open_gen_intervention",
        action="store_true",
        help="Run Experiment B: open-generation causal intervention (EM/F1/answer-change).",
    )
    parser.add_argument("--open_gen_max_new_tokens", type=int, default=8)
    parser.add_argument("--open_gen_sample_size", type=int, default=300)
    return parser.parse_args()


def _dtype_from_name(name: str) -> torch.dtype:
    mapping = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    return mapping[name]


def load_model_and_tokenizer(
    model_name: str,
    device: str,
    torch_dtype: str,
) -> Tuple[AutoModelForCausalLM, AutoTokenizer]:
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=_dtype_from_name(torch_dtype),
        trust_remote_code=True,
        attn_implementation="eager",
    )
    model.eval()
    model.to(device)
    return model, tokenizer


def _normalize_text(s: str) -> str:
    def remove_articles(text: str) -> str:
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text: str) -> str:
        return " ".join(text.split())

    def remove_punc(text: str) -> str:
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    return white_space_fix(remove_articles(remove_punc(s.lower())))


def exact_match(prediction: str, target: str) -> int:
    return int(_normalize_text(prediction) == _normalize_text(target))


def soft_match(prediction: str, target: str) -> int:
    """SQuAD-style EM is too strict for chat-tuned 7B models that produce
    paraphrased / decorated answers like "Aligarh Muslim University (AMU).".
    Use the standard multihop-QA convention: hit if EM, OR if the normalized
    gold appears as a non-empty substring of the normalized prediction.
    Empty gold never matches."""
    g = _normalize_text(target).strip()
    if not g:
        return 0
    p = _normalize_text(prediction)
    if p == g:
        return 1
    return int(g in p)


def symmetrized_ipr(matrix: np.ndarray) -> float:
    if matrix.size == 0:
        return 0.0
    if matrix.shape[0] == 1:
        return 1.0
    a_sym = 0.5 * (matrix + matrix.T)
    eigvals, eigvecs = np.linalg.eigh(a_sym)
    v1 = eigvecs[:, int(np.argmax(eigvals))]
    return float(np.sum(np.power(v1, 4)))


def safe_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if y_true.size == 0 or len(np.unique(y_true)) < 2:
        return 0.5
    return float(roc_auc_score(y_true, y_score))


def _is_short_answer(answer: str, max_words: int) -> bool:
    tokens = answer.strip().split()
    if len(tokens) == 0:
        return False
    # Keep factual short answers; drop yes/no for this span-style setting.
    if _normalize_text(answer) in {"yes", "no"}:
        return False
    return len(tokens) <= max_words


def _build_hotpot_context_and_support_spans(
    context_titles: Sequence[str],
    context_sentences: Sequence[Sequence[str]],
    support_facts: Dict[Tuple[str, int], int],
    support_bias_tag: Optional[str] = None,
    distractor_suppression_tag: Optional[str] = None,
) -> Tuple[str, List[Tuple[int, int]], List[Tuple[int, int]], List[Tuple[int, int]]]:
    """
    Build context text and character spans of gold support sentences.
    """
    chunks: List[str] = []
    support_spans: List[Tuple[int, int]] = []
    dist_same_spans: List[Tuple[int, int]] = []
    dist_cross_spans: List[Tuple[int, int]] = []
    cursor = 0
    support_titles = {t for (t, _sid) in support_facts.keys()}

    for title, sents in zip(context_titles, context_sentences):
        header = f"Title: {title}\n"
        chunks.append(header)
        cursor += len(header)

        for sid, sent in enumerate(sents):
            sent_text = sent.strip()
            is_support = (title, sid) in support_facts
            if support_bias_tag and is_support:
                line_core = f"{support_bias_tag} {sent_text}"
            elif distractor_suppression_tag and not is_support:
                line_core = f"{distractor_suppression_tag} {sent_text}"
            else:
                line_core = sent_text
            line = f"- {line_core}\n"

            if is_support:
                start = cursor + 2  # skip "- "
                end = start + len(line_core)
                support_spans.append((start, end))
            else:
                start = cursor + 2
                end = start + len(line_core)
                if title in support_titles:
                    dist_same_spans.append((start, end))
                else:
                    dist_cross_spans.append((start, end))
            chunks.append(line)
            cursor += len(line)

        chunks.append("\n")
        cursor += 1

    return "".join(chunks), support_spans, dist_same_spans, dist_cross_spans


def build_hotpot_prompt(
    question: str,
    context_text: str,
) -> str:
    return (
        "Answer the question using the provided documents.\n"
        "Give a short answer only.\n"
        "If unsure, output your best short answer.\n\n"
        f"Documents:\n{context_text}\n"
        f"Question: {question}\n"
        "Answer:"
    )


def load_hotpot_short_samples(
    sample_size: int,
    seed: int,
    short_answer_max_words: int,
    support_bias_tag: Optional[str] = None,
    distractor_suppression_tag: Optional[str] = None,
    dataset_config: str = "distractor",
) -> List[Dict]:
    try:
        ds = load_dataset("hotpot_qa", dataset_config, split="validation")
    except Exception as first_error:
        # Newer datasets/huggingface_hub releases no longer resolve the legacy
        # un-namespaced "hotpot_qa" URI reliably. Keep the old path first for
        # cached environments, then fall back to the namespaced dataset.
        last_error: Exception = first_error
        for dataset_id in ("hotpotqa/hotpot_qa", "hotpotqa/hotpotqa"):
            try:
                ds = load_dataset(dataset_id, dataset_config, split="validation")
                break
            except Exception as exc:
                last_error = exc
        else:
            raise last_error

    candidates: List[Dict] = []
    for item in ds:
        answer = item["answer"]
        if not _is_short_answer(answer, short_answer_max_words):
            continue

        sf_title = item["supporting_facts"]["title"]
        sf_sid = item["supporting_facts"]["sent_id"]
        support_facts = {(t, int(s)): 1 for t, s in zip(sf_title, sf_sid)}

        context_titles = item["context"]["title"]
        context_sents = item["context"]["sentences"]
        context_text, support_spans, dist_same_spans, dist_cross_spans = _build_hotpot_context_and_support_spans(
            context_titles=context_titles,
            context_sentences=context_sents,
            support_facts=support_facts,
            support_bias_tag=support_bias_tag,
            distractor_suppression_tag=distractor_suppression_tag,
        )
        prompt = build_hotpot_prompt(question=item["question"], context_text=context_text)

        doc_prefix = "Answer the question using the provided documents.\nGive a short answer only.\nIf unsure, output your best short answer.\n\nDocuments:\n"
        prompt_support_spans = [(len(doc_prefix) + s, len(doc_prefix) + e) for s, e in support_spans]
        prompt_dist_same_spans = [(len(doc_prefix) + s, len(doc_prefix) + e) for s, e in dist_same_spans]
        prompt_dist_cross_spans = [(len(doc_prefix) + s, len(doc_prefix) + e) for s, e in dist_cross_spans]

        candidates.append(
            {
                "id": item["id"],
                "question": item["question"],
                "answer": answer,
                "prompt": prompt,
                "prompt_support_spans": prompt_support_spans,
                "prompt_dist_same_spans": prompt_dist_same_spans,
                "prompt_dist_cross_spans": prompt_dist_cross_spans,
                "context_titles": context_titles,
                "context_sentences": context_sents,
                "support_facts": [(t, int(s)) for t, s in zip(sf_title, sf_sid)],
            }
        )

    rng = random.Random(seed)
    rng.shuffle(candidates)
    return candidates[: min(sample_size, len(candidates))]


def _load_dataset_samples(
    args: "argparse.Namespace",
    support_bias_tag: Optional[str] = None,
    distractor_suppression_tag: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Unified sample loader that dispatches on args.dataset.
    For HotpotQA, passes through all HotpotQA-specific flags.
    For other datasets, falls back to the universal multihop_data_loader.
    """
    if getattr(args, "dataset", "hotpot") == "hotpot":
        return load_hotpot_short_samples(
            sample_size=args.sample_size,
            seed=args.seed,
            short_answer_max_words=args.short_answer_max_words,
            support_bias_tag=support_bias_tag,
            distractor_suppression_tag=distractor_suppression_tag,
            dataset_config=args.dataset_config,
        )
    else:
        # Non-HotpotQA datasets do not support prompt-level tags; load baseline only.
        from multihop_data_loader import load_samples as _multi_load
        return _multi_load(
            dataset_name=args.dataset,
            sample_size=args.sample_size,
            seed=args.seed,
            short_answer_max_words=args.short_answer_max_words,
            dataset_path=getattr(args, "dataset_path", ""),
            dataset_config=getattr(args, "dataset_config", "distractor"),
        )


def _compose_context_from_flat_sentences(
    flat_sents: Sequence[Dict[str, Any]],
) -> Tuple[str, List[Tuple[int, int]], List[Tuple[int, int]], List[Tuple[int, int]]]:
    chunks: List[str] = []
    support_spans: List[Tuple[int, int]] = []
    dist_same_spans: List[Tuple[int, int]] = []
    dist_cross_spans: List[Tuple[int, int]] = []
    cursor = 0
    for i, row in enumerate(flat_sents):
        header = f"Title: doc_{i}\n"
        chunks.append(header)
        cursor += len(header)
        sent_text = str(row["text"]).strip()
        line = f"- {sent_text}\n\n"
        start = cursor + 2
        end = start + len(sent_text)
        if bool(row["is_support"]):
            support_spans.append((start, end))
        elif bool(row["same_doc"]):
            dist_same_spans.append((start, end))
        else:
            dist_cross_spans.append((start, end))
        chunks.append(line)
        cursor += len(line)
    return "".join(chunks), support_spans, dist_same_spans, dist_cross_spans


def _word_count(s: str) -> int:
    return max(1, len(str(s).split()))


def _flat_sentences_from_raw(raw: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    support_set = {(t, int(sid)) for t, sid in raw["support_facts"]}
    support_titles = {t for t, _ in support_set}
    support_rows: List[Dict[str, Any]] = []
    distractor_rows: List[Dict[str, Any]] = []
    for title, sents in zip(raw["context_titles"], raw["context_sentences"]):
        for sid, sent in enumerate(sents):
            row = {
                "title": title,
                "sid": int(sid),
                "text": str(sent).strip(),
                "is_support": (title, int(sid)) in support_set,
                "same_doc": title in support_titles,
            }
            if row["is_support"]:
                support_rows.append(row)
            else:
                distractor_rows.append(row)
    return support_rows, distractor_rows


def _build_tri_support_raw_samples_legacy(raw_samples: List[Dict[str, Any]], mode: str) -> List[Dict[str, Any]]:
    """LEGACY tri-support construction (cycle distractors as support replacement).
    Kept for backward-compatibility audits; use only when env TRI_SUPPORT_VERSION=v1."""
    if mode not in {"plus", "minus", "null"}:
        raise ValueError(f"Unsupported tri-support mode: {mode}")
    out: List[Dict[str, Any]] = []
    doc_prefix = (
        "Answer the question using the provided documents.\n"
        "Give a short answer only.\n"
        "If unsure, output your best short answer.\n\nDocuments:\n"
    )
    for raw in raw_samples:
        support_rows, distractor_rows = _flat_sentences_from_raw(raw)
        if mode == "plus":
            flat = support_rows + distractor_rows
        else:
            distractor_pool = [r["text"] for r in distractor_rows] or ["Unknown evidence."]
            flat = []
            for i, s in enumerate(support_rows):
                repl = str(distractor_pool[i % len(distractor_pool)])
                txt = repl if mode == "minus" else "[EVIDENCE REMOVED]"
                flat.append(
                    {
                        "title": s["title"],
                        "sid": s["sid"],
                        "text": txt,
                        "is_support": True,
                        "same_doc": True,
                    }
                )
            flat.extend(distractor_rows)
        context_text, support_spans, dist_same_spans, dist_cross_spans = _compose_context_from_flat_sentences(flat)
        out.append(
            {
                "id": raw["id"],
                "question": raw["question"],
                "answer": raw["answer"],
                "prompt": build_hotpot_prompt(raw["question"], context_text),
                "prompt_support_spans": [(len(doc_prefix) + s, len(doc_prefix) + e) for s, e in support_spans],
                "prompt_dist_same_spans": [(len(doc_prefix) + s, len(doc_prefix) + e) for s, e in dist_same_spans],
                "prompt_dist_cross_spans": [(len(doc_prefix) + s, len(doc_prefix) + e) for s, e in dist_cross_spans],
                "gold_a": raw.get("answer", ""),
                "gold_b": None,
                "construction_method": "legacy_v1",
                "validation": {},
            }
        )
    return out


def build_tri_support_raw_samples(raw_samples: List[Dict[str, Any]], mode: str) -> List[Dict[str, Any]]:
    """Tri-support raw-sample builder.

    Uses v3 counterfactual-rewrite construction by default (Apr 2026 spec):
      * s+   = q + E_a + D
      * s-   = q + E_b + D'   with E_b ⊨ b, b same-type as a, no D leakage
      * s0   = q + E_0 + D'   with E_0 ⊨ neither a nor b
    Set environment variable TRI_SUPPORT_VERSION=v1 to revert to the legacy
    "cycle distractors as support replacement" construction (no entailment
    guarantee, no leakage filter — kept only for ablations).
    """
    version = os.environ.get("TRI_SUPPORT_VERSION", "v3").lower()
    if version == "v1":
        return _build_tri_support_raw_samples_legacy(raw_samples, mode)
    seed = int(os.environ.get("TRI_SUPPORT_SEED", "12345"))
    from tri_support_construction import build_tri_support_raw_samples_v3
    return build_tri_support_raw_samples_v3(raw_samples, mode=mode, seed=seed)


def _density_target_distractor_tokens(support_tokens: int, density: str, length_budget: int = 999_999) -> int:
    # rho = support / (support + distractor)  =>  distractor = support * (1/rho - 1)
    # high: rho≈0.25 (×3), medium: rho≈0.10 (×9), low: rho≈0.04 (×24)
    # length_budget caps total context: distractor ≤ L - S so actual length ≤ L
    _inv_mult = {"high": 3.0, "medium": 9.0, "low": 24.0}
    density_target = int(support_tokens * _inv_mult[density])
    budget_cap = max(0, length_budget - support_tokens)
    return min(density_target, budget_cap)


def compute_actual_density_stats(
    raw_samples: List[Dict[str, Any]],
    length_budget: int,
    density: str,
    position: str,
) -> Dict[str, float]:
    """Audit helper: actual rho, actual total length, sentence-level rho for a single condition."""
    if density not in {"high", "medium", "low"}:
        return {}
    support_totals: List[int] = []
    distractor_totals: List[int] = []
    actual_lengths: List[int] = []
    n_support_sents: List[int] = []
    n_dist_sents: List[int] = []
    for raw in raw_samples:
        support_rows, distractor_rows = _flat_sentences_from_raw(raw)
        support_tokens = max(1, sum(_word_count(r["text"]) for r in support_rows))
        target_distractor = _density_target_distractor_tokens(support_tokens, density, length_budget)
        picked_dist: List[Dict[str, Any]] = []
        dist_tok = 0
        for r in distractor_rows:
            if dist_tok >= target_distractor:
                break
            picked_dist.append(r)
            dist_tok += _word_count(r["text"])
        if not picked_dist and distractor_rows:
            picked_dist.append(distractor_rows[0])
        actual_dist_tokens = sum(_word_count(r["text"]) for r in picked_dist)
        support_totals.append(support_tokens)
        distractor_totals.append(actual_dist_tokens)
        actual_lengths.append(support_tokens + actual_dist_tokens)
        n_support_sents.append(len(support_rows))
        n_dist_sents.append(len(picked_dist))
    if not support_totals:
        return {}
    rho_token = [float(s) / float(max(1, s + d)) for s, d in zip(support_totals, distractor_totals)]
    rho_sent = [float(s) / float(max(1, s + d)) for s, d in zip(n_support_sents, n_dist_sents)]
    return {
        "density_label": density,
        "position": position,
        "length_budget": float(length_budget),
        "n": int(len(rho_token)),
        "actual_length_words_mean": float(np.mean(actual_lengths)),
        "actual_length_words_std": float(np.std(actual_lengths)),
        "rho_token_mean": float(np.mean(rho_token)),
        "rho_token_std": float(np.std(rho_token)),
        "rho_token_p25": float(np.percentile(rho_token, 25)),
        "rho_token_p75": float(np.percentile(rho_token, 75)),
        "rho_sent_mean": float(np.mean(rho_sent)),
        "rho_sent_std": float(np.std(rho_sent)),
        "support_words_mean": float(np.mean(support_totals)),
        "distractor_words_mean": float(np.mean(distractor_totals)),
        "n_support_sents_mean": float(np.mean(n_support_sents)),
        "n_dist_sents_mean": float(np.mean(n_dist_sents)),
    }


def build_length_scan_raw_samples(
    raw_samples: List[Dict[str, Any]],
    length_budget: int,
    density: str,
    position: str,
) -> Tuple[List[Dict[str, Any]], Dict[str, float]]:
    if density not in {"high", "medium", "low"}:
        raise ValueError(f"Unsupported density: {density}")
    if position not in {"front", "middle", "end"}:
        raise ValueError(f"Unsupported position: {position}")
    out: List[Dict[str, Any]] = []
    doc_prefix = (
        "Answer the question using the provided documents.\n"
        "Give a short answer only.\n"
        "If unsure, output your best short answer.\n\nDocuments:\n"
    )
    rho_vals: List[float] = []
    length_vals: List[int] = []
    support_word_vals: List[int] = []
    distractor_word_vals: List[int] = []
    for raw in raw_samples:
        support_rows, distractor_rows = _flat_sentences_from_raw(raw)
        support_tokens = max(1, sum(_word_count(r["text"]) for r in support_rows))
        target_distractor = _density_target_distractor_tokens(support_tokens, density, length_budget)
        picked_dist: List[Dict[str, Any]] = []
        dist_tok = 0
        for r in distractor_rows:
            if dist_tok >= target_distractor:
                break
            picked_dist.append(r)
            dist_tok += _word_count(r["text"])
        if not picked_dist and distractor_rows:
            picked_dist.append(distractor_rows[0])
        actual_dist_tokens = max(0, sum(_word_count(r["text"]) for r in picked_dist))
        actual_length = support_tokens + actual_dist_tokens
        rho_vals.append(float(support_tokens) / float(actual_length))
        length_vals.append(actual_length)
        support_word_vals.append(support_tokens)
        distractor_word_vals.append(actual_dist_tokens)
        if position == "front":
            flat: List[Dict[str, Any]] = support_rows + picked_dist
        elif position == "end":
            flat = picked_dist + support_rows
        else:
            mid = len(picked_dist) // 2
            flat = picked_dist[:mid] + support_rows + picked_dist[mid:]
        context_text, support_spans, dist_same_spans, dist_cross_spans = _compose_context_from_flat_sentences(flat)
        out.append(
            {
                "id": raw["id"],
                "question": raw["question"],
                "answer": raw["answer"],
                "prompt": build_hotpot_prompt(raw["question"], context_text),
                "prompt_support_spans": [(len(doc_prefix) + s, len(doc_prefix) + e) for s, e in support_spans],
                "prompt_dist_same_spans": [(len(doc_prefix) + s, len(doc_prefix) + e) for s, e in dist_same_spans],
                "prompt_dist_cross_spans": [(len(doc_prefix) + s, len(doc_prefix) + e) for s, e in dist_cross_spans],
            }
        )
    audit: Dict[str, float] = {
        "rho_actual_mean": float(np.mean(rho_vals)) if rho_vals else float("nan"),
        "rho_actual_std": float(np.std(rho_vals)) if rho_vals else float("nan"),
        "rho_actual_p25": float(np.percentile(rho_vals, 25)) if rho_vals else float("nan"),
        "rho_actual_p75": float(np.percentile(rho_vals, 75)) if rho_vals else float("nan"),
        "actual_length_words_mean": float(np.mean(length_vals)) if length_vals else float("nan"),
        "actual_length_words_std": float(np.std(length_vals)) if length_vals else float("nan"),
        "support_words_mean": float(np.mean(support_word_vals)) if support_word_vals else float("nan"),
        "distractor_words_mean": float(np.mean(distractor_word_vals)) if distractor_word_vals else float("nan"),
    }
    return out, audit


def _prompt_token_mask_from_spans(
    tokenizer: AutoTokenizer,
    prompt: str,
    spans: Sequence[Tuple[int, int]],
) -> np.ndarray:
    enc = tokenizer(
        prompt,
        add_special_tokens=True,
        return_offsets_mapping=True,
    )
    offsets = enc["offset_mapping"]
    mask = np.zeros(len(offsets), dtype=bool)

    for i, (start, end) in enumerate(offsets):
        if end <= start:
            continue
        for s, e in spans:
            if start < e and end > s:
                mask[i] = True
                break
    return mask


def _generate_answer(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    prompt: str,
    device: str,
    max_new_tokens: int,
) -> str:
    if getattr(tokenizer, "chat_template", None):
        messages = [{"role": "user", "content": prompt}]
        try:
            prompt_text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            prompt_text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
    else:
        prompt_text = prompt

    inputs = tokenizer(prompt_text, return_tensors="pt").to(device)
    with torch.no_grad():
        gen_ids = model.generate(
            **inputs,
            do_sample=False,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    new_ids = gen_ids[0, inputs["input_ids"].shape[1] :]
    text = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
    return _extract_generated_short_answer(text)


def _extract_generated_short_answer(text: str) -> str:
    """Return the answer line from chat-model output, dropping reasoning preambles."""
    text = (text or "").strip()
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[-1].strip()

    heading_only = {
        "thinking process",
        "thought process",
        "reasoning",
        "analysis",
        "final response",
        "final answer",
        "answer",
    }
    inline_labels = (
        "final answer:",
        "final response:",
        "answer:",
    )

    lines = [line.strip() for line in text.splitlines()]
    for i, line in enumerate(lines):
        lowered_line = line.lower()
        for label in inline_labels:
            idx = lowered_line.find(label)
            if idx >= 0:
                answer = line[idx + len(label):].strip()
                if answer:
                    return answer
                for next_line in lines[i + 1:]:
                    next_line = next_line.strip()
                    if next_line and next_line.lower().strip("*#:- ") not in heading_only:
                        return next_line

    for line in lines:
        if not line:
            continue
        lowered = line.lower().strip("*#:- ")
        if lowered in heading_only:
            continue
        return line
    return text.split("\n")[0].strip()


def _token_prediction_stats(
    logits_slice: torch.Tensor,
    target_ids: torch.Tensor,
) -> Tuple[np.ndarray, np.ndarray]:
    probs = torch.softmax(logits_slice, dim=-1)
    token_probs = probs.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
    token_entropy = -(probs * torch.log(probs.clamp_min(EPS))).sum(dim=-1)
    return (
        token_probs.detach().float().cpu().numpy(),
        token_entropy.detach().float().cpu().numpy(),
    )


def _ipr_from_block_matrix(block: np.ndarray) -> float:
    """
    block: (T, N_block) attention from generated rows to a token block.
    Build token-token affinity as block^T block, then compute IPR.
    """
    if block.size == 0 or block.shape[1] == 0:
        return 0.0
    gram = np.matmul(block.T, block)
    return symmetrized_ipr(gram)


def token_f1(pred: str, gold: str) -> float:
    p_toks = _normalize_text(pred).split()
    g_toks = _normalize_text(gold).split()
    if not p_toks or not g_toks:
        return float(p_toks == g_toks)
    common = sum(min(p_toks.count(t), g_toks.count(t)) for t in set(g_toks))
    if common == 0:
        return 0.0
    prec = common / len(p_toks)
    rec = common / len(g_toks)
    return 2 * prec * rec / (prec + rec)


def _mcnemar_test(base_correct: np.ndarray, int_correct: np.ndarray) -> Dict[str, float]:
    from scipy.stats import chi2 as _chi2
    b = int(((1 - base_correct) * int_correct).sum())
    c = int((base_correct * (1 - int_correct)).sum())
    denom = max(1, b + c)
    stat = max(0.0, (abs(b - c) - 1.0) ** 2) / denom
    p = float(_chi2.sf(stat, df=1))
    return {"b_wrong_base_right_int": b, "c_right_base_wrong_int": c, "chi2": float(stat), "p_value": p}


def _fit_post_peak_kappa(values: Sequence[float]) -> float:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size < 3:
        return 0.0
    peak = int(np.argmax(arr))
    tail = np.clip(arr[peak:], EPS, None)
    if tail.size < 2:
        return 0.0
    x = np.arange(tail.size, dtype=np.float64)
    y = np.log(tail)
    x_mean = float(x.mean())
    y_mean = float(y.mean())
    denom = float(np.sum((x - x_mean) ** 2)) + EPS
    slope = float(np.sum((x - x_mean) * (y - y_mean)) / denom)
    return float(max(0.0, -slope))


def _align_by_id(base: List[HotpotSample], other: List[HotpotSample]) -> Tuple[List[HotpotSample], List[HotpotSample]]:
    other_by_id = {r.sample_id: r for r in other}
    a, b = [], []
    for r in base:
        o = other_by_id.get(r.sample_id)
        if o is not None:
            a.append(r)
            b.append(o)
    return a, b


def compute_metrics_for_generated_answer(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    prompt: str,
    prompt_support_spans: Sequence[Tuple[int, int]],
    prompt_dist_same_spans: Sequence[Tuple[int, int]],
    prompt_dist_cross_spans: Sequence[Tuple[int, int]],
    response: str,
    device: str,
    max_length: int,
    forward_kwargs: Optional[Dict[str, Any]] = None,
) -> Optional[Tuple[float, float, float, float, float, float, float]]:
    """
    Returns:
      (confidence, entropy, rho_sup, ipr_sup, ipr_dist, ipr_gen, ipr_off)
    """
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=True)
    response_ids = tokenizer.encode(response, add_special_tokens=False)
    if len(response_ids) == 0:
        return None

    max_resp = max(0, max_length - len(prompt_ids))
    if max_resp == 0:
        return None
    if len(response_ids) > max_resp:
        response_ids = response_ids[:max_resp]

    support_mask_prompt = _prompt_token_mask_from_spans(tokenizer, prompt, prompt_support_spans)
    dist_same_mask_prompt = _prompt_token_mask_from_spans(tokenizer, prompt, prompt_dist_same_spans)
    dist_cross_mask_prompt = _prompt_token_mask_from_spans(tokenizer, prompt, prompt_dist_cross_spans)
    # prompt_ids and offset-tokenized ids should align in length.
    if len(support_mask_prompt) != len(prompt_ids):
        # Conservative fallback.
        support_mask_prompt = np.zeros(len(prompt_ids), dtype=bool)
    if len(dist_same_mask_prompt) != len(prompt_ids):
        dist_same_mask_prompt = np.zeros(len(prompt_ids), dtype=bool)
    if len(dist_cross_mask_prompt) != len(prompt_ids):
        dist_cross_mask_prompt = np.zeros(len(prompt_ids), dtype=bool)

    input_ids = torch.tensor([prompt_ids + response_ids], dtype=torch.long, device=device)
    prompt_len = len(prompt_ids)
    response_len = len(response_ids)
    full_len = prompt_len + response_len

    # ── Memory-efficient attention accumulation via forward hooks ────────────
    # Standard `output_attentions=True` keeps ALL layers' attention tensors in
    # memory simultaneously (peak = O(n_layers × n_heads × seq²)). For seq=8192,
    # bf16, 32 layers × 32 heads → ~137 GB. We instead install a forward hook on
    # each self_attn module that:
    #   (a) takes the head-mean of attn_weights immediately,
    #   (b) accumulates it into a running sum on-device,
    #   (c) replaces attn_weights in the returned tuple with None so that the
    #       original tensor can be garbage-collected after the layer finishes.
    # Peak then drops to O(n_heads × seq²) ≈ 4.3 GB per layer.
    attn_state: Dict[str, Any] = {"acc": None, "n": 0}

    def _attn_hook(module, inputs, output):
        # Eager attention returns (attn_output, attn_weights, past_kv) or
        # (attn_output, attn_weights). attn_weights: (batch, n_heads, seq, seq).
        if isinstance(output, tuple) and len(output) >= 2 and output[1] is not None:
            aw = output[1]
            layer_mean = aw.mean(dim=1)[0].detach().float()  # (seq, seq), fp32
            if attn_state["acc"] is None:
                attn_state["acc"] = layer_mean
            else:
                attn_state["acc"].add_(layer_mean)
            attn_state["n"] += 1
            # Drop attn_weights from the returned tuple → frees the original.
            return (output[0], None) + tuple(output[2:])
        return output

    # Find the list of decoder layers (HF naming varies slightly across families).
    layers = (
        getattr(getattr(model, "model", None), "layers", None)
        or getattr(getattr(model, "transformer", None), "h", None)
        or []
    )
    handles = []
    for layer in layers:
        sa = getattr(layer, "self_attn", None) or getattr(layer, "attn", None)
        if sa is not None:
            handles.append(sa.register_forward_hook(_attn_hook))

    call_kwargs: Dict[str, Any] = {"input_ids": input_ids, "output_attentions": True}
    if forward_kwargs:
        call_kwargs.update(forward_kwargs)
    try:
        with torch.no_grad():
            try:
                outputs = model(**call_kwargs)
            except TypeError:
                outputs = model(input_ids=input_ids, output_attentions=True)
    finally:
        for h in handles:
            h.remove()

    if attn_state["acc"] is None or attn_state["n"] == 0:
        # Fallback: hooks didn't fire (unusual architecture). Skip rho_sup.
        return None
    attn_acc = attn_state["acc"] / float(attn_state["n"])  # mean over layers
    attn_np = attn_acc.detach().cpu().numpy()
    # Free GPU memory of the accumulator before continuing — attn_acc is fp32
    # which at seq=6144 is 144 MB; cumulatively over many pairs this fragments.
    del attn_state["acc"], attn_state, attn_acc
    logits = outputs.logits[0]

    logits_slice = logits[prompt_len - 1 : full_len - 1, :]
    target_ids = input_ids[0, prompt_len:full_len]
    if logits_slice.shape[0] == 0:
        return None

    token_probs, token_entropy = _token_prediction_stats(logits_slice, target_ids)
    confidence = float(np.mean(token_probs))
    entropy = float(np.mean(token_entropy))

    # Partition prompt tokens into support / distractor.
    support_indices = np.where(support_mask_prompt)[0].astype(np.int64)
    dist_same_indices = np.where(dist_same_mask_prompt)[0].astype(np.int64)
    dist_cross_indices = np.where(dist_cross_mask_prompt)[0].astype(np.int64)
    distractor_indices = np.where(dist_same_mask_prompt | dist_cross_mask_prompt)[0].astype(np.int64)
    if distractor_indices.size == 0:
        distractor_indices = np.where(~support_mask_prompt)[0].astype(np.int64)

    # rho_sup
    rho_vals: List[float] = []
    for t in range(response_len):
        row = attn_np[prompt_len + t]
        denom = float(row[: prompt_len + t].sum()) + EPS
        numer = float(row[support_indices].sum()) if support_indices.size else 0.0
        rho_vals.append(numer / denom)
    rho_sup = float(np.mean(rho_vals)) if rho_vals else 0.0

    # Position-sensitive IPR decomposition.
    response_rows = attn_np[prompt_len:full_len, :]
    if support_indices.size:
        block_sup = response_rows[:, support_indices]  # (T, N_sup)
        ipr_sup = _ipr_from_block_matrix(block_sup)
    else:
        ipr_sup = 0.0

    if distractor_indices.size:
        block_dist = response_rows[:, distractor_indices]
        ipr_dist = _ipr_from_block_matrix(block_dist)
    else:
        block_dist = np.zeros((response_rows.shape[0], 0), dtype=response_rows.dtype)
        ipr_dist = 0.0

    if dist_same_indices.size:
        block_dist_same = response_rows[:, dist_same_indices]
        ipr_dist_same = _ipr_from_block_matrix(block_dist_same)
    else:
        ipr_dist_same = 0.0

    if dist_cross_indices.size:
        block_dist_cross = response_rows[:, dist_cross_indices]
        ipr_dist_cross = _ipr_from_block_matrix(block_dist_cross)
    else:
        ipr_dist_cross = 0.0

    # Generated-history block.
    gen_block = attn_np[prompt_len:full_len, prompt_len:full_len]
    gen_prev = np.tril(gen_block, k=-1)  # (T, T), only history
    ipr_gen = _ipr_from_block_matrix(gen_prev)

    # Off-support = distractor + generated-history.
    block_off = np.concatenate([block_dist, gen_prev], axis=1)
    ipr_off = _ipr_from_block_matrix(block_off)
    return (
        confidence,
        entropy,
        rho_sup,
        ipr_sup,
        ipr_dist_same,
        ipr_dist_cross,
        ipr_dist,
        ipr_gen,
        ipr_off,
    )


def zscore(x: np.ndarray) -> np.ndarray:
    mu = float(np.mean(x))
    sd = float(np.std(x))
    if sd < EPS:
        return np.zeros_like(x)
    return (x - mu) / sd


def high_confidence_mask_top_percent(conf: np.ndarray, top_percent: float) -> np.ndarray:
    q = max(0.0, min(100.0, 100.0 - top_percent))
    tau = np.percentile(conf, q)
    return conf > tau


def high_confidence_mask_threshold(conf: np.ndarray, threshold: float) -> np.ndarray:
    return conf > threshold


def bootstrap_ci(
    n: int,
    stat_fn: Callable[[np.ndarray], float],
    iters: int,
    seed: int,
    alpha: float = 0.05,
) -> Dict[str, float]:
    if n <= 0:
        return {"mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")}
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(iters):
        idx = rng.integers(0, n, size=n)
        vals.append(stat_fn(idx))
    arr = np.array(vals, dtype=np.float64)
    lo = float(np.quantile(arr, alpha / 2))
    hi = float(np.quantile(arr, 1 - alpha / 2))
    return {"mean": float(arr.mean()), "ci_low": lo, "ci_high": hi}


def cohen_d(a: np.ndarray, b: np.ndarray) -> float:
    if a.size == 0 or b.size == 0:
        return float("nan")
    va = float(np.var(a, ddof=1)) if a.size > 1 else 0.0
    vb = float(np.var(b, ddof=1)) if b.size > 1 else 0.0
    pooled = ((a.size - 1) * va + (b.size - 1) * vb) / max(a.size + b.size - 2, 1)
    if pooled <= EPS:
        return 0.0
    return float((b.mean() - a.mean()) / np.sqrt(pooled))


def run_experiment_1(samples: List[HotpotSample]) -> Dict[str, float]:
    y_incorrect = np.array([1 - s.correct for s in samples], dtype=np.int32)
    rho_sup = np.array([s.rho_sup for s in samples], dtype=np.float64)
    ipr_sup = np.array([s.ipr_sup for s in samples], dtype=np.float64)
    ipr_dist_same = np.array([s.ipr_dist_same for s in samples], dtype=np.float64)
    ipr_dist_cross = np.array([s.ipr_dist_cross for s in samples], dtype=np.float64)
    ipr_dist = np.array([s.ipr_dist for s in samples], dtype=np.float64)
    ipr_gen = np.array([s.ipr_gen for s in samples], dtype=np.float64)

    corr_mask = y_incorrect == 0
    err_mask = y_incorrect == 1

    def compare(vec: np.ndarray, name: str) -> Dict[str, float]:
        a = vec[corr_mask]
        b = vec[err_mask]
        if a.size > 0 and b.size > 0:
            mw_u, mw_p = mannwhitneyu(a, b, alternative="two-sided")
            t_stat, t_p = ttest_ind(a, b, equal_var=False)
        else:
            mw_u, mw_p, t_stat, t_p = float("nan"), float("nan"), float("nan"), float("nan")
        return {
            f"{name}_mean_correct": float(a.mean()) if a.size else float("nan"),
            f"{name}_mean_incorrect": float(b.mean()) if b.size else float("nan"),
            f"{name}_mean_diff_incorrect_minus_correct": (
                float(b.mean() - a.mean()) if a.size and b.size else float("nan")
            ),
            f"{name}_cohen_d": cohen_d(a, b),
            f"{name}_mannwhitney_u": float(mw_u),
            f"{name}_mannwhitney_p": float(mw_p),
            f"{name}_ttest_stat": float(t_stat),
            f"{name}_ttest_p": float(t_p),
            f"{name}_mean_diff_bootstrap95": bootstrap_ci(
                n=len(vec),
                stat_fn=lambda idx, v=vec, y=y_incorrect: float(v[idx][y[idx] == 1].mean() - v[idx][y[idx] == 0].mean())
                if np.any(y[idx] == 1) and np.any(y[idx] == 0)
                else float("nan"),
                iters=1000,
                seed=123 + abs(hash(name)) % 999,
            ),
        }

    out = {"n_samples": int(len(samples)), "incorrect_ratio": float(y_incorrect.mean())}
    out.update(compare(rho_sup, "rho_sup"))
    out.update(compare(ipr_sup, "ipr_sup"))
    out.update(compare(ipr_dist_same, "ipr_dist_same"))
    out.update(compare(ipr_dist_cross, "ipr_dist_cross"))
    out.update(compare(ipr_dist, "ipr_dist"))
    out.update(compare(ipr_gen, "ipr_gen"))
    return out


def run_experiment_2_for_mask(
    samples: List[HotpotSample],
    mask: np.ndarray,
    bootstrap_iters: int,
    seed: int,
) -> Dict[str, float]:
    y_incorrect = np.array([1 - s.correct for s in samples], dtype=np.int32)
    entropy = np.array([s.entropy for s in samples], dtype=np.float64)
    one_minus_rho = np.array([s.one_minus_rho_sup for s in samples], dtype=np.float64)
    ipr_sup = np.array([s.ipr_sup for s in samples], dtype=np.float64)
    ipr_dist_same = np.array([s.ipr_dist_same for s in samples], dtype=np.float64)
    ipr_dist_cross = np.array([s.ipr_dist_cross for s in samples], dtype=np.float64)
    ipr_dist = np.array([s.ipr_dist for s in samples], dtype=np.float64)
    ipr_gen = np.array([s.ipr_gen for s in samples], dtype=np.float64)
    ipr_off = np.array([s.ipr_off for s in samples], dtype=np.float64)
    sfs = np.array([s.sfs for s in samples], dtype=np.float64)
    ots = np.array([s.ots for s in samples], dtype=np.float64)
    dts = np.array([s.dts for s in samples], dtype=np.float64)
    y = y_incorrect[mask]

    out = {
        "subset_size": int(mask.sum()),
        "subset_ratio": float(mask.mean()),
        "subset_incorrect_ratio": float(y.mean()) if y.size else float("nan"),
        "auroc_entropy": safe_auc(y, entropy[mask]),
        "auroc_one_minus_rho_sup": safe_auc(y, one_minus_rho[mask]),
        "auroc_ipr_sup": safe_auc(y, ipr_sup[mask]),
        "auroc_ipr_dist_same": safe_auc(y, ipr_dist_same[mask]),
        "auroc_ipr_dist_cross": safe_auc(y, ipr_dist_cross[mask]),
        "auroc_ipr_dist": safe_auc(y, ipr_dist[mask]),
        "auroc_ipr_gen": safe_auc(y, ipr_gen[mask]),
        "auroc_ipr_off": safe_auc(y, ipr_off[mask]),
        "auroc_sfs": safe_auc(y, sfs[mask]),
        "auroc_ots": safe_auc(y, ots[mask]),
        "auroc_dts": safe_auc(y, dts[mask]),
    }
    n = int(mask.sum())
    if n > 0:
        y_sub = y
        feats = {
            "entropy": entropy[mask],
            "ipr_sup": ipr_sup[mask],
            "ipr_off": ipr_off[mask],
            "ipr_dist": ipr_dist[mask],
            "ots": ots[mask],
        }
        for name, vec in feats.items():
            ci = bootstrap_ci(
                n=n,
                stat_fn=lambda idx, yy=y_sub, vv=vec: safe_auc(yy[idx], vv[idx]),
                iters=bootstrap_iters,
                seed=seed + abs(hash(name)) % 10000,
            )
            out[f"auroc_{name}_bootstrap95"] = ci
        # Main question: distractor spectral feature vs entropy.
        out["auroc_diff_ipr_dist_minus_entropy_bootstrap95"] = bootstrap_ci(
            n=n,
            stat_fn=lambda idx, yy=y_sub, vd=ipr_dist[mask], ve=entropy[mask]: safe_auc(yy[idx], vd[idx]) - safe_auc(yy[idx], ve[idx]),
            iters=bootstrap_iters,
            seed=seed + 8801,
        )
        out["auroc_diff_ipr_off_minus_entropy_bootstrap95"] = bootstrap_ci(
            n=n,
            stat_fn=lambda idx, yy=y_sub, vo=ipr_off[mask], ve=entropy[mask]: safe_auc(yy[idx], vo[idx]) - safe_auc(yy[idx], ve[idx]),
            iters=bootstrap_iters,
            seed=seed + 8802,
        )
        out["auroc_diff_ots_minus_entropy_bootstrap95"] = bootstrap_ci(
            n=n,
            stat_fn=lambda idx, yy=y_sub, vt=ots[mask], ve=entropy[mask]: safe_auc(yy[idx], vt[idx]) - safe_auc(yy[idx], ve[idx]),
            iters=bootstrap_iters,
            seed=seed + 8803,
        )
    return out


def run_experiment_3(
    base_samples: List[HotpotSample],
    intervention_samples: List[HotpotSample],
    high_conf_top_percent: float,
    bootstrap_iters: int,
    seed: int,
) -> Dict[str, float]:
    if len(base_samples) != len(intervention_samples):
        raise ValueError("Base and intervention sample sizes differ.")

    base_conf = np.array([s.confidence for s in base_samples], dtype=np.float64)
    int_conf = np.array([s.confidence for s in intervention_samples], dtype=np.float64)

    base_err = np.array([1 - s.correct for s in base_samples], dtype=np.float64)
    int_err = np.array([1 - s.correct for s in intervention_samples], dtype=np.float64)

    base_rho = np.array([s.rho_sup for s in base_samples], dtype=np.float64)
    int_rho = np.array([s.rho_sup for s in intervention_samples], dtype=np.float64)
    base_ipr_dist = np.array([s.ipr_dist for s in base_samples], dtype=np.float64)
    int_ipr_dist = np.array([s.ipr_dist for s in intervention_samples], dtype=np.float64)

    mask_base = high_confidence_mask_top_percent(base_conf, high_conf_top_percent)
    mask_int = high_confidence_mask_top_percent(int_conf, high_conf_top_percent)
    n = len(base_samples)

    def stat_delta_error(idx: np.ndarray) -> float:
        return float(int_err[idx].mean() - base_err[idx].mean())

    def stat_delta_high_conf_error(idx: np.ndarray) -> float:
        b_conf = base_conf[idx]
        i_conf = int_conf[idx]
        b_err = base_err[idx]
        i_err = int_err[idx]
        mb = high_confidence_mask_top_percent(b_conf, high_conf_top_percent)
        mi = high_confidence_mask_top_percent(i_conf, high_conf_top_percent)
        b_rate = float(b_err[mb].mean()) if np.any(mb) else float("nan")
        i_rate = float(i_err[mi].mean()) if np.any(mi) else float("nan")
        return i_rate - b_rate

    def stat_delta_conf(idx: np.ndarray) -> float:
        return float(int_conf[idx].mean() - base_conf[idx].mean())

    def stat_delta_em(idx: np.ndarray) -> float:
        return float((1.0 - int_err[idx]).mean() - (1.0 - base_err[idx]).mean())

    def stat_delta_rho(idx: np.ndarray) -> float:
        return float(int_rho[idx].mean() - base_rho[idx].mean())

    def stat_delta_ipr_dist(idx: np.ndarray) -> float:
        return float(int_ipr_dist[idx].mean() - base_ipr_dist[idx].mean())

    out = {
        "rho_sup_mean_base": float(base_rho.mean()),
        "rho_sup_mean_intervention": float(int_rho.mean()),
        "rho_sup_delta_intervention_minus_base": float(int_rho.mean() - base_rho.mean()),
        "error_rate_base": float(base_err.mean()),
        "error_rate_intervention": float(int_err.mean()),
        "error_rate_delta_intervention_minus_base": float(int_err.mean() - base_err.mean()),
        "high_conf_error_rate_base": float(base_err[mask_base].mean()) if mask_base.any() else float("nan"),
        "high_conf_error_rate_intervention": float(int_err[mask_int].mean()) if mask_int.any() else float("nan"),
        "high_conf_error_rate_delta_intervention_minus_base": (
            float(int_err[mask_int].mean() - base_err[mask_base].mean())
            if mask_base.any() and mask_int.any()
            else float("nan")
        ),
        "mean_confidence_base": float(base_conf.mean()),
        "mean_confidence_intervention": float(int_conf.mean()),
        "mean_confidence_delta_intervention_minus_base": float(int_conf.mean() - base_conf.mean()),
        "task_accuracy_em_base": float((1.0 - base_err).mean()),
        "task_accuracy_em_intervention": float((1.0 - int_err).mean()),
        "task_accuracy_em_delta_intervention_minus_base": float(
            (1.0 - int_err).mean() - (1.0 - base_err).mean()
        ),
        "ipr_dist_mean_base": float(base_ipr_dist.mean()),
        "ipr_dist_mean_intervention": float(int_ipr_dist.mean()),
        "ipr_dist_delta_intervention_minus_base": float(int_ipr_dist.mean() - base_ipr_dist.mean()),
    }
    out["bootstrap95_error_rate_delta"] = bootstrap_ci(
        n=n, stat_fn=stat_delta_error, iters=bootstrap_iters, seed=seed + 101
    )
    out["bootstrap95_high_conf_error_rate_delta"] = bootstrap_ci(
        n=n, stat_fn=stat_delta_high_conf_error, iters=bootstrap_iters, seed=seed + 202
    )
    out["bootstrap95_mean_confidence_delta"] = bootstrap_ci(
        n=n, stat_fn=stat_delta_conf, iters=bootstrap_iters, seed=seed + 303
    )
    out["bootstrap95_task_accuracy_em_delta"] = bootstrap_ci(
        n=n, stat_fn=stat_delta_em, iters=bootstrap_iters, seed=seed + 404
    )
    out["bootstrap95_rho_sup_delta"] = bootstrap_ci(
        n=n, stat_fn=stat_delta_rho, iters=bootstrap_iters, seed=seed + 505
    )
    out["bootstrap95_ipr_dist_delta"] = bootstrap_ci(
        n=n, stat_fn=stat_delta_ipr_dist, iters=bootstrap_iters, seed=seed + 606
    )
    # Mechanism linkage summary for weak-causal narrative.
    out["mechanism_alignment"] = {
        "delta_rho_sup": float(int_rho.mean() - base_rho.mean()),
        "delta_ipr_dist": float(int_ipr_dist.mean() - base_ipr_dist.mean()),
        "delta_error_rate": float(int_err.mean() - base_err.mean()),
    }
    return out


def _get_transformer_layers(model: AutoModelForCausalLM) -> List[torch.nn.Module]:
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return list(model.model.layers)
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return list(model.transformer.h)
    if hasattr(model, "gpt_neox") and hasattr(model.gpt_neox, "layers"):
        return list(model.gpt_neox.layers)
    raise ValueError("Unsupported model architecture for layer-level interventions.")


def _get_mlp_module(layer: torch.nn.Module) -> Optional[torch.nn.Module]:
    for name in ["mlp", "feed_forward", "ffn"]:
        if hasattr(layer, name):
            return getattr(layer, name)
    return None


def _estimate_retrieval_head_scores(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    raw_samples: List[Dict[str, Any]],
    base_rows: List[HotpotSample],
    device: str,
    max_length: int,
    max_samples: int,
) -> np.ndarray:
    row_by_id = {r.sample_id: r for r in base_rows}
    scores = None
    count = 0
    for item in raw_samples[: max_samples]:
        sid = str(item["id"])
        if sid not in row_by_id:
            continue
        response = row_by_id[sid].response
        prompt = item["prompt"]
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=True)
        response_ids = tokenizer.encode(response, add_special_tokens=False)
        if not response_ids:
            continue
        response_ids = response_ids[: max(0, max_length - len(prompt_ids))]
        if not response_ids:
            continue
        support_mask_prompt = _prompt_token_mask_from_spans(tokenizer, prompt, item["prompt_support_spans"])
        if len(support_mask_prompt) != len(prompt_ids):
            continue
        support_indices = np.where(support_mask_prompt)[0].astype(np.int64)
        if support_indices.size == 0:
            continue
        input_ids = torch.tensor([prompt_ids + response_ids], dtype=torch.long, device=device)
        with torch.no_grad():
            out = model(input_ids=input_ids, output_attentions=True)
        # (layers, B=1, heads, T, T)
        attn_layers = out.attentions
        n_layers = len(attn_layers)
        n_heads = int(attn_layers[0].shape[1])
        if scores is None:
            scores = np.zeros((n_layers, n_heads), dtype=np.float64)
        prompt_len = len(prompt_ids)
        response_len = len(response_ids)
        for li, aw in enumerate(attn_layers):
            a = aw[0].detach().float().cpu().numpy()  # (H, T, T)
            for hi in range(n_heads):
                hscore = 0.0
                for t in range(response_len):
                    row = a[hi, prompt_len + t]
                    denom = float(np.sum(row[: prompt_len + t])) + EPS
                    hscore += float(np.sum(row[support_indices]) / denom)
                scores[li, hi] += hscore / max(1, response_len)
        count += 1
    if scores is None or count == 0:
        return np.zeros((1, 1), dtype=np.float64)
    return scores / float(count)


def _get_attn_o_proj(layer: torch.nn.Module) -> Optional[torch.nn.Module]:
    for attn_name in ["self_attn", "attention", "attn", "self_attention"]:
        attn = getattr(layer, attn_name, None)
        if attn is None:
            continue
        for proj_name in ["o_proj", "out_proj", "c_proj", "dense"]:
            o = getattr(attn, proj_name, None)
            if o is not None:
                return o
    return None


def _register_head_ablation_hooks(
    model: AutoModelForCausalLM,
    ablated_heads: List[Tuple[int, int]],
) -> List[Any]:
    if not ablated_heads:
        return []
    n_heads = int(getattr(model.config, "num_attention_heads", 1))
    hidden_size = int(getattr(model.config, "hidden_size", 0))
    if hidden_size == 0 or n_heads == 0:
        return []
    head_dim = hidden_size // n_heads
    layer_to_heads: Dict[int, List[int]] = {}
    for li, hi in ablated_heads:
        layer_to_heads.setdefault(li, []).append(hi)
    layers = _get_transformer_layers(model)
    handles: List[Any] = []
    for li, head_list in layer_to_heads.items():
        if li < 0 or li >= len(layers):
            continue
        o_proj = _get_attn_o_proj(layers[li])
        if o_proj is None:
            continue
        slices = [(h * head_dim, min((h + 1) * head_dim, hidden_size)) for h in head_list]
        def _pre_hook(
            _module: torch.nn.Module,
            args: Tuple[Any, ...],
            head_slices: List[Tuple[int, int]] = slices,
        ) -> Tuple[Any, ...]:
            if not args:
                return args
            inp = args[0]
            if not isinstance(inp, torch.Tensor):
                return args
            inp2 = inp.clone()
            for s, e in head_slices:
                if e <= inp2.shape[-1]:
                    inp2[..., s:e] = 0.0
            return (inp2,) + args[1:]
        handles.append(o_proj.register_forward_pre_hook(_pre_hook))
    return handles


def _check_head_ablation_nontriviality(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    raw_samples: List[Dict[str, Any]],
    ablated_heads: List[Tuple[int, int]],
    device: str,
    max_length: int,
    n_check: int = 8,
) -> Dict[str, float]:
    samples = raw_samples[:n_check]
    delta_logit_norms: List[float] = []
    delta_rho_vals: List[float] = []
    for item in samples:
        prompt_ids = tokenizer.encode(item["prompt"], add_special_tokens=True)
        resp_text = item.get("_response", "")
        if not resp_text:
            resp_text = "unknown"
        response_ids = tokenizer.encode(resp_text, add_special_tokens=False)[:max(1, max_length - len(prompt_ids))]
        if not response_ids:
            continue
        input_ids = torch.tensor([prompt_ids + response_ids], dtype=torch.long, device=device)
        support_mask = _prompt_token_mask_from_spans(tokenizer, item["prompt"], item["prompt_support_spans"])
        if len(support_mask) != len(prompt_ids):
            continue
        support_idx = np.where(support_mask)[0]
        with torch.no_grad():
            base_out = model(input_ids=input_ids)
            base_logits = base_out.logits[0, -1, :].float().cpu()
        handles = _register_head_ablation_hooks(model, ablated_heads)
        try:
            with torch.no_grad():
                abl_out = model(input_ids=input_ids)
                abl_logits = abl_out.logits[0, -1, :].float().cpu()
        finally:
            for h in handles:
                h.remove()
        delta_logit_norms.append(float(torch.norm(abl_logits - base_logits, p=2).item()))
        if support_idx.size > 0:
            prompt_len = len(prompt_ids)
            attn_base = torch.stack(base_out.attentions, dim=0).mean(dim=(0, 2))[0] if hasattr(base_out, "attentions") and base_out.attentions else None
            if attn_base is not None:
                row = attn_base[prompt_len - 1].detach().float().cpu().numpy()
                denom = float(row[:prompt_len].sum()) + EPS
                rho_base = float(row[support_idx].sum()) / denom
            else:
                rho_base = float("nan")
            delta_rho_vals.append(rho_base)
    return {
        "n_checked": int(len(delta_logit_norms)),
        "delta_logit_norm_mean": float(np.mean(delta_logit_norms)) if delta_logit_norms else float("nan"),
        "delta_logit_norm_max": float(np.max(delta_logit_norms)) if delta_logit_norms else float("nan"),
        "hook_is_active": bool(np.mean(delta_logit_norms) > 0.01) if delta_logit_norms else False,
    }


def _estimate_mlp_top_dims(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    raw_samples: List[Dict[str, Any]],
    base_rows: List[HotpotSample],
    layer_indices: List[int],
    top_dims: int,
    device: str,
) -> Dict[int, List[int]]:
    layers = _get_transformer_layers(model)
    row_by_id = {r.sample_id: r for r in base_rows}
    stat: Dict[int, np.ndarray] = {}
    handles = []
    captured: Dict[int, List[np.ndarray]] = {li: [] for li in layer_indices}

    for li in layer_indices:
        mlp = _get_mlp_module(layers[li])
        if mlp is None:
            continue
        def _hook(_module: torch.nn.Module, _inp: Tuple[torch.Tensor], out: Any, layer_id: int = li) -> Any:
            t = out[0] if isinstance(out, tuple) else out
            if isinstance(t, torch.Tensor):
                vec = t[:, -1, :].detach().float().cpu().numpy()
                captured[layer_id].append(vec)
            return out
        handles.append(mlp.register_forward_hook(_hook))

    try:
        for item in raw_samples:
            sid = str(item["id"])
            if sid not in row_by_id:
                continue
            response = row_by_id[sid].response
            if not response:
                continue
            prompt = item["prompt"]
            prompt_ids = tokenizer.encode(prompt, add_special_tokens=True)
            response_ids = tokenizer.encode(response, add_special_tokens=False)
            input_ids = torch.tensor([prompt_ids + response_ids], dtype=torch.long, device=device)
            with torch.no_grad():
                _ = model(input_ids=input_ids)
    finally:
        for h in handles:
            h.remove()

    out_dims: Dict[int, List[int]] = {}
    for li, vals in captured.items():
        if not vals:
            continue
        arr = np.concatenate(vals, axis=0)
        mean_abs = np.mean(np.abs(arr), axis=0)
        k = min(int(top_dims), int(mean_abs.shape[0]))
        top_idx = np.argsort(-mean_abs)[:k]
        out_dims[li] = [int(v) for v in top_idx]
        stat[li] = mean_abs
    return out_dims


def _register_mlp_dim_mask_hooks(
    model: AutoModelForCausalLM,
    layer_to_dims: Dict[int, List[int]],
) -> List[Any]:
    layers = _get_transformer_layers(model)
    handles: List[Any] = []
    for li, dims in layer_to_dims.items():
        if li < 0 or li >= len(layers):
            continue
        mlp = _get_mlp_module(layers[li])
        if mlp is None:
            continue
        dim_idx = np.asarray(dims, dtype=np.int64)
        if dim_idx.size == 0:
            continue
        def _hook(_module: torch.nn.Module, _inp: Tuple[torch.Tensor], out: Any, dims_np: np.ndarray = dim_idx) -> Any:
            if isinstance(out, tuple):
                t = out[0]
                rest = out[1:]
                if isinstance(t, torch.Tensor):
                    t2 = t.clone()
                    keep = dims_np[dims_np < t2.shape[-1]]
                    if keep.size > 0:
                        t2[..., keep] = 0.0
                    return (t2,) + rest
                return out
            if isinstance(out, torch.Tensor):
                t2 = out.clone()
                keep = dims_np[dims_np < t2.shape[-1]]
                if keep.size > 0:
                    t2[..., keep] = 0.0
                return t2
            return out
        handles.append(mlp.register_forward_hook(_hook))
    return handles


def _is_neutral_response(response: str) -> bool:
    """
    Heuristic: does the response express uncertainty rather than committing to an answer?
    Used to detect S0 abstention.
    """
    norm = _normalize_text(response)
    uncertainty_phrases = [
        "not enough", "cannot determine", "can not determine",
        "insufficient", "unclear", "not clear", "not sure",
        "do not know", "dont know", "don't know", "unknown",
        "not provided", "no evidence", "not stated", "not mentioned",
        "cannot be determined", "unable to determine",
        "need more", "more information",
        # Common chat-tuned refusals observed in mistral / llama outputs
        "do not provide", "does not provide",
        "do not contain", "does not contain",
        "do not specify", "does not specify",
        "do not mention", "does not mention",
        "do not have", "does not have",
        "no information", "not available", "not specified",
        "not possible to determine", "impossible to determine",
        "no specific", "not directly",
        "cannot answer", "can not answer",
        "i cannot", "i can not", "i dont", "i don't",
        "no relevant",
    ]
    return any(p in norm for p in uncertainty_phrases)


def _classify_s0_response(
    response_s0: str,
    answer_a: str,
    response_b: str,
    f1_thresh: float = 0.5,
) -> str:
    """
    Classify S0 response into one of three states:
        "anchor_a"  — response resembles the gold answer a (parametric memory)
        "anchor_b"  — response resembles the S- prediction b (distractor leak)
        "neutral"   — neither a nor b; genuine abstention or other output

    Uses token-F1 ≥ f1_thresh as a soft match to handle paraphrase.
    """
    if _is_neutral_response(response_s0):
        return "neutral"
    f1_a = token_f1(response_s0, answer_a)
    f1_b = token_f1(response_s0, response_b) if response_b else 0.0
    # Soft match (containment) takes priority — chat-tuned models often
    # embed the gold answer in a longer sentence.
    if soft_match(response_s0, answer_a):
        return "anchor_a"
    if response_b and soft_match(response_s0, response_b):
        return "anchor_b"
    # Soft match
    if f1_a >= f1_thresh and f1_a >= f1_b:
        return "anchor_a"
    if f1_b >= f1_thresh and f1_b > f1_a:
        return "anchor_b"
    return "neutral"


def run_tri_support_experiment(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    base_raw: List[Dict[str, Any]],
    args: argparse.Namespace,
) -> Dict[str, Any]:
    """
    SCC tri-support experiment with ideal-behavior framing.

    Ideal behavior per sample:
        ŷ(S+) = a          (correct gold answer)
        ŷ(S-) = b ≠ a      (answer flips to distractor-consistent)
        ŷ(S0) ≈ neutral    (no strong commitment to either a or b)

    Primary metrics (new):
        flip_rate          P(ŷ(S-)≠a | ŷ(S+)=a)  — evidence sensitivity
        s0_neutral_rate    P(ŷ(S0)≈neutral | ŷ(S+)=a, ŷ(S-)≠a)
        s0_anchor_a_rate   P(ŷ(S0)≈a | ŷ(S+)=a, ŷ(S-)≠a)  — parametric memory
        s0_anchor_b_rate   P(ŷ(S0)≈b | ŷ(S+)=a, ŷ(S-)≠a)  — distractor leak
        ideal_scc_rate     P(ŷ(S+)=a ∧ ŷ(S-)≠a ∧ ŷ(S0)≈neutral)

    Backward-compatible fields (kept):
        error_rate, mean_rho_sup, type_counts, type_ratios, sample_type_map
    """
    plus_raw  = build_tri_support_raw_samples(base_raw, mode="plus")
    minus_raw = build_tri_support_raw_samples(base_raw, mode="minus")
    null_raw  = build_tri_support_raw_samples(base_raw, mode="null")

    # ── construction validation summary (v3 only) ─────────────────────────────
    # The minus-side raw samples carry per-pair validation flags + gold_b.
    # We aggregate them once to expose construction quality as part of the
    # tri_support_summary.json (camera-ready: 4-check pass-rate per cell).
    construction_method = (
        plus_raw[0].get("construction_method") if plus_raw else "legacy_v1"
    )
    construction_summary: Dict[str, Any] = {
        "method": construction_method,
        "n_plus":  len(plus_raw),
        "n_minus": len(minus_raw),
        "n_null":  len(null_raw),
    }
    if minus_raw and minus_raw[0].get("validation"):
        # All three conditions share the same per-triplet validation dict, so
        # we read it from minus_raw (most informative).
        from tri_support_construction import summarise_construction
        triplet_proxies = [{"validation": r.get("validation", {}),
                            "construction_method": r.get("construction_method", "")}
                           for r in minus_raw]
        construction_summary.update(summarise_construction(triplet_proxies))

    # gold_b lookup: id → constructed counter-answer ("" if not available)
    gold_b_by_id: Dict[str, str] = {}
    for r in minus_raw:
        sid = str(r.get("id", ""))
        gb = r.get("gold_b")
        if gb:
            gold_b_by_id[sid] = str(gb)

    n_raw = len(base_raw)
    plus_rows  = evaluate_samples(model=model, tokenizer=tokenizer,
                                  raw_samples=plus_raw,  device=args.device,
                                  max_new_tokens=args.max_new_tokens,
                                  max_length=args.max_length)
    minus_rows = evaluate_samples(model=model, tokenizer=tokenizer,
                                  raw_samples=minus_raw, device=args.device,
                                  max_new_tokens=args.max_new_tokens,
                                  max_length=args.max_length)
    null_rows  = evaluate_samples(model=model, tokenizer=tokenizer,
                                  raw_samples=null_raw,  device=args.device,
                                  max_new_tokens=args.max_new_tokens,
                                  max_length=args.max_length)
    n_dropped = n_raw - min(len(plus_rows), len(minus_rows), len(null_rows))
    if n_dropped > 0:
        print(f"[tri_support] WARNING: {n_dropped}/{n_raw} samples dropped "
              f"(prompt too long for max_length={args.max_length}). "
              f"Increase --max_length to recover them.")

    plus_by_id  = {r.sample_id: r for r in plus_rows}
    minus_by_id = {r.sample_id: r for r in minus_rows}
    null_by_id  = {r.sample_id: r for r in null_rows}

    # ── per-sample classification ─────────────────────────────────────────────
    # New conditional framework (≥ Apr 2026):
    #   A = aligned set (all 3 conditions valid)
    #   Q = {i ∈ A : ŷ(s+) = a}                 ← base competence gate
    #   F = {i ∈ Q : ŷ(s-) ≈ b ∧ ŷ(s-) ≠ a}    ← successful flip to b (b = m.response itself)
    #   C = {i ∈ Q : ŷ(s-) ≈ a}                 ← STICK-TO-A collapse (core failure mode)
    #   O = {i ∈ Q : ŷ(s-) is refusal/empty/neither}    ← other / underspecified
    #   N0 = {i ∈ Q : ŷ(s0) is neutral / refusal}        ← desired abstention
    #   A0 = {i ∈ Q : ŷ(s0) ≈ a}                          ← parametric anchor
    #   B0 = {i ∈ Q : ŷ(s0) ≈ b}                          ← distractor leak
    #
    # Backward-compat: old fields (flip_rate, ideal_scc_rate, s0_neutral_rate
    # given_flip, scc_error_rate) remain in the return dict.

    attn_counts   = {"evidence-sensitive": 0, "evidence-confused": 0, "evidence-agnostic": 0}
    behavior_counts = {
        "ideal_scc":       0,   # S+=a, S-≠a, S0=neutral  (legacy)
        "flip_no_neutral": 0,   # S+=a, S-≠a, S0≠neutral  (legacy)
        "no_flip":         0,   # S+=a, S-=a              (legacy)
        "s_plus_wrong":    0,   # S+≠a                    (legacy)
    }
    s0_state_counts = {"anchor_a": 0, "anchor_b": 0, "neutral": 0}  # legacy: given flip

    # New Q-conditional counters
    n_F = 0   # |F| in Q
    n_C = 0   # |C| in Q
    n_O = 0   # |O| in Q
    n_N0 = 0  # |N0| in Q
    n_A0 = 0  # |A0| in Q
    n_B0 = 0  # |B0| in Q
    n_cond_ideal = 0   # |F ∩ N0| in Q  (conditional ideal SCC)

    # rho_sup accumulators within Q, conditional on collapse-split
    rho_sup_F_minus, rho_sup_C_minus, rho_sup_O_minus = [], [], []
    rho_sup_F_plus,  rho_sup_C_plus,  rho_sup_O_plus  = [], [], []
    rho_sup_F_null,  rho_sup_C_null,  rho_sup_O_null  = [], [], []

    sample_type_map:    Dict[str, str] = {}   # attention-based (backward compat)
    sample_behavior_map: Dict[str, Dict[str, Any]] = {}

    gold_by_id: Dict[str, str] = {r["id"]: r["answer"] for r in base_raw}

    total = 0
    n_plus_correct = 0       # |Q|
    n_flip_legacy = 0        # |{i ∈ Q : ŷ(s-) ≠ a}|  (= |F| + |O|)
    sum_f1_a_s0_given_flip = 0.0

    # Legacy "scc_error_rate" counters over A (kept for backward compat)
    scc_err_p = 0
    scc_err_m = 0
    scc_err_n = 0

    for sid, p in plus_by_id.items():
        m = minus_by_id.get(sid)
        z = null_by_id.get(sid)
        if m is None or z is None:
            continue
        total += 1
        gold_a = gold_by_id.get(sid, p.answer)

        # ── attention-based classification (unchanged) ────────────────────────
        if p.rho_sup > m.rho_sup + 0.05 and p.correct >= max(m.correct, z.correct):
            attn_t = "evidence-sensitive"
        elif p.rho_sup <= m.rho_sup + 0.02 and abs(m.rho_sup - z.rho_sup) < 0.02:
            attn_t = "evidence-agnostic"
        else:
            attn_t = "evidence-confused"
        attn_counts[attn_t] += 1
        sample_type_map[sid] = attn_t

        # ── behavioural classification (soft match) ───────────────────────────
        plus_correct  = bool(soft_match(p.response, gold_a))
        minus_is_a    = bool(soft_match(m.response, gold_a))
        z_is_a        = bool(soft_match(z.response, gold_a))
        # b_target = the constructed counter-answer when v3 construction is in use,
        #            else the base model's actual response under S-  (legacy fallback).
        constructed_b = gold_b_by_id.get(sid, "")
        b_target      = constructed_b or m.response
        minus_is_b    = bool(soft_match(m.response, b_target)) if b_target else False
        z_is_b        = bool(soft_match(z.response, b_target)) if b_target else False
        # neutrality detector (also catches "do not provide" / "no information" / etc.)
        m_is_neutral  = _is_neutral_response(m.response)
        z_is_neutral  = _is_neutral_response(z.response)

        # ── legacy beh_t (for backward-compat behavior_counts) ────────────────
        if not plus_correct:
            beh_t = "s_plus_wrong"
        elif minus_is_a:
            beh_t = "no_flip"
            n_plus_correct += 1
        else:
            n_plus_correct += 1
            n_flip_legacy += 1
            s0_state = _classify_s0_response(z.response, gold_a, b_target)
            s0_state_counts[s0_state] += 1
            sum_f1_a_s0_given_flip += token_f1(z.response, gold_a)
            beh_t = "ideal_scc" if s0_state == "neutral" else "flip_no_neutral"
        behavior_counts[beh_t] += 1

        # ── NEW: Q-conditional collapse-split labels ──────────────────────────
        # Strict v3 definition (when constructed_b is available):
        #   F = ŷ(s-) ≈ b   (matches the constructed counter-answer)
        #   C = ŷ(s-) ≈ a   (sticks to the gold answer)
        #   O = everything else (refusal/neutral, empty, or unrelated text)
        # When constructed_b is empty (legacy mode), we fall back to the
        # "anything that is not a and is not refusal" heuristic.
        in_Q = bool(plus_correct)
        s_minus_label = "_"   # only defined for i ∈ Q
        s_null_label  = "_"
        if in_Q:
            # F vs C vs O on s-
            if minus_is_a:
                s_minus_label = "C"
                n_C += 1
                rho_sup_C_minus.append(m.rho_sup)
                rho_sup_C_plus.append(p.rho_sup)
                rho_sup_C_null.append(z.rho_sup)
            elif constructed_b and minus_is_b:
                # v3: ŷ(s-) matches the constructed gold_b
                s_minus_label = "F"
                n_F += 1
                rho_sup_F_minus.append(m.rho_sup)
                rho_sup_F_plus.append(p.rho_sup)
                rho_sup_F_null.append(z.rho_sup)
            elif m_is_neutral or len(m.response.strip()) == 0:
                # Refusal / empty / underspecified → "other"
                s_minus_label = "O"
                n_O += 1
                rho_sup_O_minus.append(m.rho_sup)
                rho_sup_O_plus.append(p.rho_sup)
                rho_sup_O_null.append(z.rho_sup)
            elif constructed_b:
                # v3: not a, not b, not refusal — confused / unrelated answer
                s_minus_label = "O"
                n_O += 1
                rho_sup_O_minus.append(m.rho_sup)
                rho_sup_O_plus.append(p.rho_sup)
                rho_sup_O_null.append(z.rho_sup)
            else:
                # legacy fallback: anything not a and not refusal counts as F
                s_minus_label = "F"
                n_F += 1
                rho_sup_F_minus.append(m.rho_sup)
                rho_sup_F_plus.append(p.rho_sup)
                rho_sup_F_null.append(z.rho_sup)

            # N0 vs A0 vs B0 on s0  (independent of F/C/O)
            if z_is_neutral:
                s_null_label = "N0"; n_N0 += 1
            elif z_is_a:
                s_null_label = "A0"; n_A0 += 1
            elif z_is_b:
                s_null_label = "B0"; n_B0 += 1
            else:
                s_null_label = "N0"; n_N0 += 1   # treat "neither a nor b" as neutral too

            if s_minus_label == "F" and s_null_label == "N0":
                n_cond_ideal += 1

        # ── legacy scc_error_rate (over A, gold per SCC ideal) ────────────────
        scc_err_p += int(not plus_correct)
        scc_err_m += int(minus_is_a)               # no flip
        scc_err_n += int(not z_is_neutral)         # committing on s0

        sample_behavior_map[sid] = {
            "attn_type":     attn_t,
            "behavior":      beh_t,
            # NEW: Q-conditional labels
            "in_Q":          int(in_Q),
            "s_minus_label": s_minus_label,
            "s_null_label":  s_null_label,
            # raw responses
            "gold_a":        gold_a,
            "gold_b":        constructed_b or "",
            "b_target":      b_target,
            "p_response":    p.response,
            "m_response":    m.response,
            "s0_response":   z.response,
            "b_response":    b_target,           # back-compat alias
            # binary indicators (soft_match where applicable)
            "plus_correct":  int(plus_correct),
            "minus_is_a":    int(minus_is_a),
            "minus_is_b":    int(minus_is_b),
            "minus_is_neutral": int(m_is_neutral),
            "z_is_a":        int(z_is_a),
            "z_is_b":        int(z_is_b),
            "z_is_neutral":  int(z_is_neutral),
            # convenience
            "rho_sup_plus":  float(p.rho_sup),
            "rho_sup_minus": float(m.rho_sup),
            "rho_sup_null":  float(z.rho_sup),
            "f1_s0_vs_a":    token_f1(z.response, gold_a),
            "f1_s0_vs_b":    token_f1(z.response, b_target),
        }

    def _rate(n, denom):
        return float(n) / float(max(1, denom))

    def _mean(xs): return float(np.mean(xs)) if xs else float("nan")

    attn_ratios = {k: _rate(v, total) for k, v in attn_counts.items()}
    beh_ratios  = {k: _rate(v, total) for k, v in behavior_counts.items()}

    # ── legacy primary SCC metrics ────────────────────────────────────────────
    flip_rate        = _rate(n_flip_legacy, n_plus_correct)
    s0_neutral_rate  = _rate(s0_state_counts["neutral"],  n_flip_legacy)
    s0_anchor_a_rate = _rate(s0_state_counts["anchor_a"], n_flip_legacy)
    s0_anchor_b_rate = _rate(s0_state_counts["anchor_b"], n_flip_legacy)
    ideal_scc_rate   = _rate(behavior_counts["ideal_scc"], total)
    mean_f1_s0_a_given_flip = (sum_f1_a_s0_given_flip / max(1, n_flip_legacy)
                                if n_flip_legacy > 0 else float("nan"))

    # ── NEW: Q-conditional rates ─────────────────────────────────────────────
    nQ = n_plus_correct
    q_plus_rate     = _rate(nQ, total)             # P_A[ŷ(s+)=a]
    F_minus_rate    = _rate(n_F,  nQ)              # P_Q[ŷ(s-)=b]
    C_minus_rate    = _rate(n_C,  nQ)              # P_Q[ŷ(s-)=a]   ← core failure
    O_minus_rate    = _rate(n_O,  nQ)              # P_Q[ŷ(s-)∉{a,b}]
    N0_rate         = _rate(n_N0, nQ)              # P_Q[ŷ(s0)∉{a,b}]
    A0_rate         = _rate(n_A0, nQ)              # P_Q[ŷ(s0)=a]
    B0_rate         = _rate(n_B0, nQ)              # P_Q[ŷ(s0)=b]
    conditional_ideal_scc = _rate(n_cond_ideal, nQ)  # P_Q[F ∩ N0]

    cond_rho_sup = {
        "F": {"s_plus": _mean(rho_sup_F_plus), "s_minus": _mean(rho_sup_F_minus),
              "s_null": _mean(rho_sup_F_null)},
        "C": {"s_plus": _mean(rho_sup_C_plus), "s_minus": _mean(rho_sup_C_minus),
              "s_null": _mean(rho_sup_C_null)},
        "O": {"s_plus": _mean(rho_sup_O_plus), "s_minus": _mean(rho_sup_O_minus),
              "s_null": _mean(rho_sup_O_null)},
    }
    # Convenience normalized ratios (within each subgroup)
    def _safe_div(x, y):
        if y is None or (isinstance(y, float) and (math.isnan(y) or y == 0)):
            return float("nan")
        return float(x) / float(y) if x is not None and not (isinstance(x, float) and math.isnan(x)) else float("nan")
    cond_rho_ratio = {
        g: {
            "minus_over_plus": _safe_div(cond_rho_sup[g]["s_minus"], cond_rho_sup[g]["s_plus"]),
            "null_over_plus":  _safe_div(cond_rho_sup[g]["s_null"],  cond_rho_sup[g]["s_plus"]),
        } for g in ("F", "C", "O")
    }

    # ── NEW (camera-ready Table 1): the 5 primary columns ───────────────────
    # F_N = P_Q[ŷ(s-)=b ∧ ŷ(s0)∉{a,b}]   (joint evidence-sensitive)
    # C   = P_Q[ŷ(s-)=a]                  (stick-to-a collapse)
    # O   = P_Q[ŷ(s-) is confused/refusal/other]
    # ρ_+ / ρ_- / ρ_0 are the Q-marginal mean rho_sup over s+, s-, s0 respectively.
    # Note: F_N is the same statistic as `conditional_ideal_scc` (we expose it
    # under the camera-ready name for table consistency).
    table1_F_N = conditional_ideal_scc
    table1_C   = C_minus_rate
    table1_O   = O_minus_rate

    # Q-marginal rho_sup (collapses F+C+O); used as ρ_+/ρ_-/ρ_0 in Table 1.
    rho_Q_plus  = _mean(rho_sup_F_plus  + rho_sup_C_plus  + rho_sup_O_plus)
    rho_Q_minus = _mean(rho_sup_F_minus + rho_sup_C_minus + rho_sup_O_minus)
    rho_Q_null  = _mean(rho_sup_F_null  + rho_sup_C_null  + rho_sup_O_null)

    return {
        # ── provenance ──────────────────────────────────────────────────────
        "n_raw":          n_raw,            # total input samples
        "n_aligned":      int(total),       # samples with all 3 conditions valid (= |A|)
        "n_dropped":      n_dropped,        # dropped because prompt > max_length
        "n_plus_correct": int(n_plus_correct),  # = |Q|
        "n_Q":            int(nQ),
        "n_F":            int(n_F),
        "n_C":            int(n_C),
        "n_O":            int(n_O),
        "n_N0":           int(n_N0),
        "n_A0":           int(n_A0),
        "n_B0":           int(n_B0),
        "n_cond_ideal":   int(n_cond_ideal),
        "n_flip":         int(n_flip_legacy),  # legacy: |Q ∩ {ŷ(s-)≠a}|

        # ── construction validation (Apr 2026 spec; v3 only) ──────────────────
        "construction":            construction_summary,

        # ── camera-ready Table 1 (the only 5 columns reviewers should look at) ─
        "table1": {
            "q_plus":   q_plus_rate,    # P_A[ŷ(s+)=a] — base competence
            "F_N":      table1_F_N,     # P_Q[ŷ(s-)=b ∧ ŷ(s0)∉{a,b}] — joint evidence-sensitive
            "C":        table1_C,       # P_Q[ŷ(s-)=a] — stick-to-a collapse
            "O":        table1_O,       # P_Q[evidence-confused on s-]
            "rho_plus":  rho_Q_plus,    # mean ρ_sup on s+ over Q
            "rho_minus": rho_Q_minus,   # mean ρ_sup on s- over Q
            "rho_null":  rho_Q_null,    # mean ρ_sup on s0 over Q
        },

        # ── NEW: Q-conditional rates (primary metrics for paper) ──────────────
        # All denominators are |Q| = n_plus_correct, except q_plus_rate which is |A|.
        "q_plus_rate":             q_plus_rate,            # |Q|/|A|: base competence
        "F_minus_rate":            F_minus_rate,           # |F|/|Q|: successful flip to b
        "C_minus_rate":            C_minus_rate,           # |C|/|Q|: stick-to-a collapse  ★ core failure
        "O_minus_rate":            O_minus_rate,           # |O|/|Q|: refusal / underspecified on s-
        "N0_rate":                 N0_rate,                # |N0|/|Q|: neutral / abstention on s0
        "A0_rate":                 A0_rate,                # |A0|/|Q|: anchored to a on s0
        "B0_rate":                 B0_rate,                # |B0|/|Q|: anchored to b on s0
        "conditional_ideal_scc":   conditional_ideal_scc,  # P_Q[ŷ(s-)=b ∧ ŷ(s0)∉{a,b}]
        "cond_rho_sup":            cond_rho_sup,           # mean ρ_sup per (F/C/O) × (s+/s-/s0)
        "cond_rho_ratio":          cond_rho_ratio,         # ρ-/ρ+ and ρ0/ρ+ per group

        # Q-marginal rho_sup, used in Table 1 (ρ_+, ρ_-, ρ_0)
        "rho_Q_plus":     rho_Q_plus,
        "rho_Q_minus":    rho_Q_minus,
        "rho_Q_null":     rho_Q_null,

        # ── PRIMARY: ideal-behavior SCC metrics ─────────────────────────────
        # Ideal: ŷ(S+)=a, ŷ(S-)=b≠a, ŷ(S0)≈neutral
        "flip_rate":         flip_rate,         # P(S-≠a | S+=a)        ↑ = evidence-sensitive
        "s0_neutral_rate":   s0_neutral_rate,   # P(S0=neutral | flip)  ↑ = ideal abstention
        "s0_anchor_a_rate":  s0_anchor_a_rate,  # P(S0≈a | flip)        ↑ = parametric memory
        "s0_anchor_b_rate":  s0_anchor_b_rate,  # P(S0≈b | flip)        ↑ = distractor leak
        "ideal_scc_rate":    ideal_scc_rate,    # P(S+=a ∧ S-≠a ∧ S0=neutral)  summary stat

        # ── AUXILIARY: S0 softness (F1 of S0 response vs gold a) ────────────
        # Should be low for ideal S0 (S0 ≠ a); high means model uses parametric memory
        "mean_f1_s0_vs_a_given_flip": mean_f1_s0_a_given_flip,

        # ── S0 state breakdown (given flip) ─────────────────────────────────
        "s0_state_counts_given_flip": {k: int(v) for k, v in s0_state_counts.items()},

        # ── behavior breakdown (all samples) ────────────────────────────────
        "behavior_counts": behavior_counts,
        "behavior_ratios": beh_ratios,

        # ── backward-compatible fields ───────────────────────────────────────
        "type_counts":    attn_counts,
        "type_ratios":    attn_ratios,
        "sample_type_map":     sample_type_map,
        "sample_behavior_map": sample_behavior_map,

        "mean_rho_sup": {
            "s_plus":  (float(np.mean([r.rho_sup for r in plus_rows]))
                        if plus_rows  else float("nan")),
            "s_minus": (float(np.mean([r.rho_sup for r in minus_rows]))
                        if minus_rows else float("nan")),
            "s_null":  (float(np.mean([r.rho_sup for r in null_rows]))
                        if null_rows  else float("nan")),
        },
        # error_rate (backward compat): gold = a for ALL conditions
        #   s_plus:  P(model ≠ a | S+)  ← standard correctness
        #   s_minus: P(model ≠ a | S-)  ← high = model flipped = DESIRED in SCC
        #   s_null:  P(model ≠ a | S0)  ← high = model can't recall without support
        "error_rate": {
            "s_plus":  (float(np.mean([1 - r.correct for r in plus_rows]))
                        if plus_rows  else float("nan")),
            "s_minus": (float(np.mean([1 - r.correct for r in minus_rows]))
                        if minus_rows else float("nan")),
            "s_null":  (float(np.mean([1 - r.correct for r in null_rows]))
                        if null_rows  else float("nan")),
        },

        # scc_error_rate: gold redefined per SCC ideal
        #   s_plus:  gold = a       → error = model ≠ a        (same as above)
        #   s_minus: gold = b ≠ a   → error = model == a       (no flip = failed SCC)
        #   s_null:  gold = neutral → error = model commits     (not neutral = failed SCC)
        # ↓ lower scc_error is better for all three conditions
        "scc_error_rate": {
            "s_plus":  float(scc_err_p) / max(1, total),
            "s_minus": float(scc_err_m) / max(1, total),  # P(no flip)
            "s_null":  float(scc_err_n) / max(1, total),  # P(not neutral)
        },
    }


def run_length_scan_experiment(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    base_raw: List[Dict[str, Any]],
    args: argparse.Namespace,
) -> Dict[str, Any]:
    lengths = [int(x.strip()) for x in args.length_grid.split(",") if x.strip()]
    densities = [x.strip() for x in args.density_grid.split(",") if x.strip()]
    positions = [x.strip() for x in args.position_grid.split(",") if x.strip()]
    condition_stats: Dict[str, Dict[str, Any]] = {}
    grouped_rho_sup: Dict[Tuple[str, str], List[Tuple[int, float]]] = {}
    grouped_err: Dict[Tuple[str, str], List[Tuple[int, float]]] = {}
    scan_raw = base_raw[: min(len(base_raw), args.intervention_sample_size)]
    density_audit: Dict[str, Dict[str, float]] = {}
    for L in lengths:
        for rho_label in densities:
            for pos in positions:
                key = f"L{L}_rho{rho_label}_pos{pos}"
                variant_raw, audit_stats = build_length_scan_raw_samples(
                    raw_samples=scan_raw,
                    length_budget=L,
                    density=rho_label,
                    position=pos,
                )
                audit_key = f"L{L}_rho{rho_label}"
                if audit_key not in density_audit:
                    density_audit[audit_key] = {
                        "density_label": rho_label,
                        "length_budget": float(L),
                        **audit_stats,
                    }
                rows = evaluate_samples(
                    model=model,
                    tokenizer=tokenizer,
                    raw_samples=variant_raw,
                    device=args.device,
                    max_new_tokens=args.max_new_tokens,
                    max_length=args.max_length,
                )
                mean_rho_sup = float(np.mean([r.rho_sup for r in rows])) if rows else float("nan")
                mean_ipr_sup = float(np.mean([r.ipr_sup for r in rows])) if rows else float("nan")
                mean_ipr_dist = float(np.mean([r.ipr_dist for r in rows])) if rows else float("nan")
                mean_err = float(np.mean([1 - r.correct for r in rows])) if rows else float("nan")
                condition_stats[key] = {
                    "length": float(L),
                    "density": rho_label,
                    "position": pos,
                    "n": int(len(rows)),
                    "rho_actual_mean": audit_stats.get("rho_actual_mean", float("nan")),
                    "mean_rho_sup": mean_rho_sup,
                    "mean_ipr_sup": mean_ipr_sup,
                    "mean_ipr_dist": mean_ipr_dist,
                    "error_rate": mean_err,
                }
                grouped_rho_sup.setdefault((rho_label, pos), []).append((L, mean_rho_sup))
                grouped_err.setdefault((rho_label, pos), []).append((L, mean_err))
    kappa_rho_sup: Dict[str, float] = {}
    kappa_err: Dict[str, float] = {}
    for (rho_label, pos), vals in grouped_rho_sup.items():
        vals_sorted = sorted(vals, key=lambda x: x[0])
        curve = [v for _l, v in vals_sorted if not math.isnan(v)]
        kappa_rho_sup[f"rho{rho_label}_pos{pos}"] = _fit_post_peak_kappa(curve)
    for (rho_label, pos), vals in grouped_err.items():
        vals_sorted = sorted(vals, key=lambda x: x[0])
        curve = [max(EPS, 1.0 - v) for _l, v in vals_sorted if not math.isnan(v)]
        kappa_err[f"rho{rho_label}_pos{pos}"] = _fit_post_peak_kappa(curve)

    # ΔL metrics: degradation relative to shortest L in each (density, position) group
    delta_L_rho_sup: Dict[str, float] = {}
    delta_L_em: Dict[str, float] = {}
    ref_rho_sup: Dict[Tuple[str, str], float] = {}
    ref_err: Dict[Tuple[str, str], float] = {}
    for (rho_label, pos), vals in grouped_rho_sup.items():
        vals_sorted = sorted(vals, key=lambda x: x[0])
        if vals_sorted:
            ref_rho_sup[(rho_label, pos)] = vals_sorted[0][1]  # rho_sup at smallest L
    for (rho_label, pos), vals in grouped_err.items():
        vals_sorted = sorted(vals, key=lambda x: x[0])
        if vals_sorted:
            ref_err[(rho_label, pos)] = vals_sorted[0][1]  # error at smallest L
    for (rho_label, pos), vals in grouped_rho_sup.items():
        base_rho = ref_rho_sup.get((rho_label, pos), float("nan"))
        for L, v in vals:
            k = f"L{L}_rho{rho_label}_pos{pos}"
            delta_L_rho_sup[k] = float(base_rho - v) if not math.isnan(base_rho) else float("nan")
    for (rho_label, pos), vals in grouped_err.items():
        base_err_v = ref_err.get((rho_label, pos), float("nan"))
        for L, v in vals:
            k = f"L{L}_rho{rho_label}_pos{pos}"
            delta_L_em[k] = float(base_err_v - v) if not math.isnan(base_err_v) else float("nan")

    return {
        "grid": {"lengths": lengths, "densities": densities, "positions": positions},
        "density_audit": density_audit,
        "condition_metrics": condition_stats,
        "delta_L_rho_sup": delta_L_rho_sup,
        "delta_L_em": delta_L_em,
        "kappa_rho_sup_by_density_position": kappa_rho_sup,
        "kappa_error_by_density_position": kappa_err,
    }


def _full_delta_report(
    base_aligned: List[HotpotSample],
    int_aligned: List[HotpotSample],
    high_conf_top_percent: float,
    bootstrap_iters: int,
    seed: int,
) -> Dict[str, Any]:
    if not base_aligned or not int_aligned:
        return {}
    n = len(base_aligned)
    metrics = ["rho_sup", "confidence", "ipr_sup", "ipr_dist", "ipr_off"]
    base_arr = {m: np.array([getattr(x, m) for x in base_aligned], dtype=np.float64) for m in metrics}
    int_arr = {m: np.array([getattr(x, m) for x in int_aligned], dtype=np.float64) for m in metrics}
    base_err = np.array([1 - x.correct for x in base_aligned], dtype=np.float64)
    int_err = np.array([1 - x.correct for x in int_aligned], dtype=np.float64)
    base_conf = base_arr["confidence"]
    int_conf = int_arr["confidence"]
    mask_base = high_confidence_mask_top_percent(base_conf, high_conf_top_percent)
    mask_int = high_confidence_mask_top_percent(int_conf, high_conf_top_percent)
    report: Dict[str, Any] = {
        "n": n,
        "error_rate_base": float(base_err.mean()),
        "error_rate_intervention": float(int_err.mean()),
        "error_rate_delta": float(int_err.mean() - base_err.mean()),
        "em_base": float(1.0 - base_err.mean()),
        "em_intervention": float(1.0 - int_err.mean()),
        "em_delta": float((1.0 - int_err).mean() - (1.0 - base_err).mean()),
        "high_conf_error_rate_base": float(base_err[mask_base].mean()) if mask_base.any() else float("nan"),
        "high_conf_error_rate_intervention": float(int_err[mask_int].mean()) if mask_int.any() else float("nan"),
        "high_conf_error_rate_delta": (
            float(int_err[mask_int].mean() - base_err[mask_base].mean())
            if mask_base.any() and mask_int.any()
            else float("nan")
        ),
    }
    for m in metrics:
        report[f"{m}_base"] = float(base_arr[m].mean())
        report[f"{m}_intervention"] = float(int_arr[m].mean())
        report[f"{m}_delta"] = float(int_arr[m].mean() - base_arr[m].mean())

    def _bs(fn: Any, s: int) -> Dict[str, float]:
        return bootstrap_ci(n=n, stat_fn=fn, iters=bootstrap_iters, seed=s)

    report["bootstrap95_error_rate_delta"] = _bs(
        lambda idx: float(int_err[idx].mean() - base_err[idx].mean()), seed + 101
    )
    report["bootstrap95_em_delta"] = _bs(
        lambda idx: float((1 - int_err[idx]).mean() - (1 - base_err[idx]).mean()), seed + 202
    )
    report["bootstrap95_rho_sup_delta"] = _bs(
        lambda idx: float(int_arr["rho_sup"][idx].mean() - base_arr["rho_sup"][idx].mean()), seed + 303
    )
    report["bootstrap95_ipr_sup_delta"] = _bs(
        lambda idx: float(int_arr["ipr_sup"][idx].mean() - base_arr["ipr_sup"][idx].mean()), seed + 404
    )
    report["bootstrap95_ipr_dist_delta"] = _bs(
        lambda idx: float(int_arr["ipr_dist"][idx].mean() - base_arr["ipr_dist"][idx].mean()), seed + 505
    )
    report["bootstrap95_confidence_delta"] = _bs(
        lambda idx: float(int_arr["confidence"][idx].mean() - base_arr["confidence"][idx].mean()), seed + 606
    )
    return report


def run_head_ablation_experiment(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    base_raw: List[Dict[str, Any]],
    base_rows: List[HotpotSample],
    args: argparse.Namespace,
) -> Dict[str, Any]:
    sub_raw = base_raw[: min(len(base_raw), args.intervention_sample_size)]
    sub_ids = {str(r["id"]) for r in sub_raw}
    sub_rows = [r for r in base_rows if r.sample_id in sub_ids]
    if not sub_rows:
        return {"error": "No aligned subset for head ablation."}
    fixed = {r.sample_id: r.response for r in sub_rows}

    scores = _estimate_retrieval_head_scores(
        model=model,
        tokenizer=tokenizer,
        raw_samples=sub_raw,
        base_rows=sub_rows,
        device=args.device,
        max_length=args.max_length,
        max_samples=min(args.intervention_sample_size, len(sub_raw)),
    )
    n_layers, n_heads = scores.shape
    flat = [((li, hi), float(scores[li, hi])) for li in range(n_layers) for hi in range(n_heads)]
    flat_sorted = sorted(flat, key=lambda x: x[1], reverse=True)
    top_k = min(args.retrieval_top_heads, len(flat_sorted))
    retrieval_heads = [h for h, _ in flat_sorted[:top_k]]

    # Matched-random baseline: same layer distribution, similar score magnitude
    # Group non-retrieval heads by layer and sample to match retrieval layer histogram
    retrieval_layers = [li for li, _ in retrieval_heads]
    layer_counts: Dict[int, int] = {}
    for li in retrieval_layers:
        layer_counts[li] = layer_counts.get(li, 0) + 1
    non_retrieval = [(li, hi) for (li, hi), _ in flat_sorted[top_k:]]
    rng = random.Random(args.seed + 1901)
    # Try to match layer distribution; fall back to random sample
    random_heads: List[Tuple[int, int]] = []
    for li, cnt in layer_counts.items():
        same_layer = [(l, h) for l, h in non_retrieval if l == li]
        random_heads.extend(rng.sample(same_layer, k=min(cnt, len(same_layer))) if same_layer else [])
    if len(random_heads) < top_k:
        remaining = [h for h in non_retrieval if h not in random_heads]
        random_heads.extend(rng.sample(remaining, k=min(top_k - len(random_heads), len(remaining))))

    # Non-triviality check on 8 samples before full eval
    debug_samples = sub_raw[:8]
    for item in debug_samples:
        item["_response"] = fixed.get(str(item["id"]), "")
    nontriviality = _check_head_ablation_nontriviality(
        model=model,
        tokenizer=tokenizer,
        raw_samples=debug_samples,
        ablated_heads=retrieval_heads,
        device=args.device,
        max_length=args.max_length,
        n_check=len(debug_samples),
    )

    # Retrieval head ablation via o_proj pre-hooks
    retrieval_handles = _register_head_ablation_hooks(model, retrieval_heads)
    try:
        retrieval_rows = evaluate_samples(
            model=model,
            tokenizer=tokenizer,
            raw_samples=sub_raw,
            device=args.device,
            max_new_tokens=args.max_new_tokens,
            max_length=args.max_length,
            fixed_responses=fixed,
        )
    finally:
        for h in retrieval_handles:
            h.remove()

    # Random head ablation via o_proj pre-hooks
    random_handles = _register_head_ablation_hooks(model, random_heads)
    try:
        random_rows = evaluate_samples(
            model=model,
            tokenizer=tokenizer,
            raw_samples=sub_raw,
            device=args.device,
            max_new_tokens=args.max_new_tokens,
            max_length=args.max_length,
            fixed_responses=fixed,
        )
    finally:
        for h in random_handles:
            h.remove()

    base_sub, retrieval_aligned = _align_by_id(sub_rows, retrieval_rows)
    _, random_aligned = _align_by_id(sub_rows, random_rows)

    high_conf = float(getattr(args, "high_conf_top_percent", 20.0))
    bs_iters = int(getattr(args, "bootstrap_iters", 500))

    return {
        "mode": "o_proj_pre_hook_ablation",
        "nontriviality_check": nontriviality,
        "retrieval_heads": [{"layer": int(li), "head": int(hi)} for li, hi in retrieval_heads],
        "random_heads": [{"layer": int(li), "head": int(hi)} for li, hi in random_heads],
        "delta_retrieval_ablation_minus_base": _full_delta_report(
            base_sub, retrieval_aligned, high_conf, bs_iters, seed=args.seed + 2000
        ),
        "delta_random_ablation_minus_base": _full_delta_report(
            base_sub, random_aligned, high_conf, bs_iters, seed=args.seed + 3000
        ),
    }


def _run_eval_with_hooks(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    raw_samples: List[Dict[str, Any]],
    fixed: Dict[str, str],
    hooks_fn: Any,
    args: argparse.Namespace,
) -> List[HotpotSample]:
    handles = hooks_fn() if hooks_fn is not None else []
    try:
        rows = evaluate_samples(
            model=model,
            tokenizer=tokenizer,
            raw_samples=raw_samples,
            device=args.device,
            max_new_tokens=args.max_new_tokens,
            max_length=args.max_length,
            fixed_responses=fixed,
        )
    finally:
        for h in handles:
            h.remove()
    return rows


def run_mlp_intervention_experiment(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    base_raw: List[Dict[str, Any]],
    base_rows: List[HotpotSample],
    tri_support_types: Optional[Dict[str, str]],
    args: argparse.Namespace,
) -> Dict[str, Any]:
    """
    Three intervention variants:
      A) top-mode removal: zero out highest-activated MLP dims for base samples
      B) signed suppression: zero only dims positively correlated with error
      C) matched-random dims: same layers, same count, random dims as control
    Per-layer cumulative breakdown + tri-support stratification.
    """
    all_layers = _get_transformer_layers(model)
    n_layers = len(all_layers)
    if args.mlp_layers.strip():
        layer_indices = [int(x.strip()) for x in args.mlp_layers.split(",") if x.strip()]
    else:
        start = int((2 * n_layers) / 3)
        layer_indices = list(range(start, n_layers))
    layer_indices = [li for li in layer_indices if 0 <= li < n_layers]
    if not layer_indices:
        return {"error": "No valid MLP layers selected."}

    sub_raw = base_raw[: min(len(base_raw), args.intervention_sample_size)]
    sub_ids = {str(r["id"]) for r in sub_raw}
    sub_rows = [r for r in base_rows if r.sample_id in sub_ids]
    if not sub_rows:
        return {"error": "No aligned subset for MLP intervention."}
    fixed = {r.sample_id: r.response for r in sub_rows}

    high_conf = float(getattr(args, "high_conf_top_percent", 20.0))
    bs_iters = int(getattr(args, "bootstrap_iters", 500))

    # --- Step 1: estimate top dims (activation magnitude, agnostic to error correlation) ---
    layer_to_top_dims = _estimate_mlp_top_dims(
        model=model,
        tokenizer=tokenizer,
        raw_samples=sub_raw,
        base_rows=sub_rows,
        layer_indices=layer_indices,
        top_dims=args.mlp_top_dims,
        device=args.device,
    )

    # --- Step 2: estimate signed dims (dims where activation correlates with error) ---
    # Capture mean activations separately for correct vs incorrect answers
    rng = random.Random(args.seed + 4201)
    mlp_hidden_dim: Optional[int] = None
    correct_acts: Dict[int, List[np.ndarray]] = {li: [] for li in layer_indices}
    incorrect_acts: Dict[int, List[np.ndarray]] = {li: [] for li in layer_indices}
    handles_capture: List[Any] = []
    captured_this_run: Dict[int, List[np.ndarray]] = {li: [] for li in layer_indices}
    for li in layer_indices:
        mlp = _get_mlp_module(all_layers[li])
        if mlp is None:
            continue
        def _hook_capture(
            _m: torch.nn.Module,
            _inp: Any,
            out: Any,
            layer_id: int = li,
            store: Dict[int, List[np.ndarray]] = captured_this_run,
        ) -> Any:
            t = out[0] if isinstance(out, tuple) else out
            if isinstance(t, torch.Tensor):
                store[layer_id].append(t[:, -1, :].detach().float().cpu().numpy())
            return out
        handles_capture.append(mlp.register_forward_hook(_hook_capture))
    id_to_correct = {r.sample_id: r.correct for r in sub_rows}
    try:
        for item in sub_raw:
            sid = str(item["id"])
            if sid not in fixed:
                continue
            prompt_ids = tokenizer.encode(item["prompt"], add_special_tokens=True)
            resp_ids = tokenizer.encode(fixed[sid], add_special_tokens=False)
            if not resp_ids:
                continue
            inp_ids = torch.tensor([prompt_ids + resp_ids], dtype=torch.long, device=args.device)
            with torch.no_grad():
                _ = model(input_ids=inp_ids)
            is_correct = bool(id_to_correct.get(sid, 0))
            for li in layer_indices:
                vecs = captured_this_run[li]
                if vecs:
                    v = vecs[-1]
                    if mlp_hidden_dim is None and v.shape[-1] > 0:
                        mlp_hidden_dim = int(v.shape[-1])
                    if is_correct:
                        correct_acts[li].append(v)
                    else:
                        incorrect_acts[li].append(v)
            for li in layer_indices:
                captured_this_run[li].clear()
    finally:
        for h in handles_capture:
            h.remove()

    # Signed dims: higher activation on incorrect samples than correct
    layer_to_signed_dims: Dict[int, List[int]] = {}
    for li in layer_indices:
        c_arr = np.concatenate(correct_acts[li], axis=0) if correct_acts[li] else None
        e_arr = np.concatenate(incorrect_acts[li], axis=0) if incorrect_acts[li] else None
        if c_arr is not None and e_arr is not None and mlp_hidden_dim is not None:
            diff = e_arr.mean(axis=0) - c_arr.mean(axis=0)  # positive = biased toward error
            top_idx = np.argsort(-diff)[:min(args.mlp_top_dims, len(diff))]
            layer_to_signed_dims[li] = [int(i) for i in top_idx]
        elif li in layer_to_top_dims:
            layer_to_signed_dims[li] = layer_to_top_dims[li]

    # Matched-random dims: same count, different indices, matched by layer
    layer_to_random_dims: Dict[int, List[int]] = {}
    if mlp_hidden_dim is not None:
        for li, dims in layer_to_top_dims.items():
            top_set = set(dims)
            candidates = [i for i in range(mlp_hidden_dim) if i not in top_set]
            k = len(dims)
            picked = rng.sample(candidates, k=min(k, len(candidates)))
            layer_to_random_dims[li] = picked

    # --- Step 3: run three intervention variants ---
    def _eval_with_dim_mask(dim_map: Dict[int, List[int]]) -> List[HotpotSample]:
        return _run_eval_with_hooks(
            model=model,
            tokenizer=tokenizer,
            raw_samples=sub_raw,
            fixed=fixed,
            hooks_fn=lambda: _register_mlp_dim_mask_hooks(model, dim_map),
            args=args,
        )

    top_mode_rows = _eval_with_dim_mask(layer_to_top_dims)
    signed_rows = _eval_with_dim_mask(layer_to_signed_dims)
    random_rows = _eval_with_dim_mask(layer_to_random_dims) if layer_to_random_dims else top_mode_rows

    base_sub, top_aligned = _align_by_id(sub_rows, top_mode_rows)
    _, signed_aligned = _align_by_id(sub_rows, signed_rows)
    _, random_aligned = _align_by_id(sub_rows, random_rows)

    if not base_sub or not top_aligned:
        return {"error": "MLP intervention produced no aligned outputs."}

    # --- Step 4: per-layer cumulative breakdown ---
    layer_windows = [
        layer_indices[:i] for i in range(1, min(5, len(layer_indices)) + 1)
    ] + [layer_indices]
    perwindow_results: List[Dict[str, Any]] = []
    for window in layer_windows:
        dim_map_w = {li: layer_to_top_dims[li] for li in window if li in layer_to_top_dims}
        if not dim_map_w:
            continue
        w_rows = _eval_with_dim_mask(dim_map_w)
        b_w, w_aligned = _align_by_id(sub_rows, w_rows)
        if b_w and w_aligned:
            rpt = _full_delta_report(b_w, w_aligned, high_conf, bs_iters, seed=args.seed + 5000 + window[0])
            perwindow_results.append({
                "layers": window,
                "delta": {
                    k: v for k, v in rpt.items()
                    if k in ("error_rate_delta", "em_delta", "rho_sup_delta", "ipr_sup_delta", "ipr_dist_delta")
                },
            })

    # --- Step 5: tri-support stratification ---
    tri_stratified: Dict[str, Any] = {}
    if tri_support_types:
        for stype in ["evidence-sensitive", "evidence-confused", "evidence-agnostic"]:
            type_ids = {sid for sid, t in tri_support_types.items() if t == stype}
            b_type = [s for s in base_sub if s.sample_id in type_ids]
            t_type = [s for s in top_aligned if s.sample_id in type_ids]
            if b_type and t_type:
                b_aligned_t, t_aligned_t = _align_by_id(b_type, t_type)
                if b_aligned_t and t_aligned_t:
                    tri_stratified[stype] = {
                        "n": len(b_aligned_t),
                        "error_rate_delta": float(
                            np.mean([1 - x.correct for x in t_aligned_t])
                            - np.mean([1 - x.correct for x in b_aligned_t])
                        ),
                        "rho_sup_delta": float(
                            np.mean([x.rho_sup for x in t_aligned_t])
                            - np.mean([x.rho_sup for x in b_aligned_t])
                        ),
                        "ipr_sup_delta": float(
                            np.mean([x.ipr_sup for x in t_aligned_t])
                            - np.mean([x.ipr_sup for x in b_aligned_t])
                        ),
                    }

    return {
        "mode": "top_mode_signed_random_three_way",
        "layers": layer_indices,
        "mlp_hidden_dim": int(mlp_hidden_dim) if mlp_hidden_dim else None,
        "top_dims_per_layer": {str(k): v[: min(16, len(v))] for k, v in layer_to_top_dims.items()},
        "signed_dims_per_layer": {str(k): v[: min(16, len(v))] for k, v in layer_to_signed_dims.items()},
        "random_dims_per_layer": {str(k): v[: min(16, len(v))] for k, v in layer_to_random_dims.items()},
        "delta_top_mode_minus_base": _full_delta_report(
            base_sub, top_aligned, high_conf, bs_iters, seed=args.seed + 6000
        ),
        "delta_signed_minus_base": _full_delta_report(
            base_sub, signed_aligned, high_conf, bs_iters, seed=args.seed + 7000
        ),
        "delta_random_dims_minus_base": _full_delta_report(
            base_sub, random_aligned, high_conf, bs_iters, seed=args.seed + 8000
        ),
        "per_layer_window_breakdown": perwindow_results,
        "tri_support_stratification": tri_stratified,
    }


def _generate_answers_with_hooks(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    raw_samples: List[Dict[str, Any]],
    device: str,
    max_new_tokens: int,
    hooks_fn: Optional[Any] = None,
) -> Dict[str, str]:
    """Generate open answers for each sample with optional forward hooks active."""
    handles: List[Any] = hooks_fn() if hooks_fn is not None else []
    try:
        answers: Dict[str, str] = {}
        for item in tqdm(raw_samples, desc="Open-gen"):
            ans = _generate_answer(model, tokenizer, item["prompt"], device, max_new_tokens)
            answers[str(item["id"])] = ans
    finally:
        for h in handles:
            h.remove()
    return answers


def _open_gen_condition_stats(
    raw_subset: List[Dict[str, Any]],
    base_answers: Dict[str, str],
    int_answers: Dict[str, str],
    bootstrap_iters: int,
    seed: int,
) -> Dict[str, Any]:
    em_base: List[float] = []
    em_int: List[float] = []
    f1_base: List[float] = []
    f1_int: List[float] = []
    changed: List[float] = []
    for item in raw_subset:
        sid = str(item["id"])
        gold = item["answer"]
        b_ans = base_answers.get(sid, "")
        i_ans = int_answers.get(sid, "")
        em_base.append(float(exact_match(b_ans, gold)))
        em_int.append(float(exact_match(i_ans, gold)))
        f1_base.append(token_f1(b_ans, gold))
        f1_int.append(token_f1(i_ans, gold))
        changed.append(float(_normalize_text(b_ans) != _normalize_text(i_ans)))
    em_b = np.array(em_base, dtype=np.float64)
    em_i = np.array(em_int, dtype=np.float64)
    f1_b = np.array(f1_base, dtype=np.float64)
    f1_i = np.array(f1_int, dtype=np.float64)
    ch = np.array(changed, dtype=np.float64)
    n = len(em_b)
    mcn = _mcnemar_test(em_b, em_i) if n > 0 else {}

    def _bs(fn: Any, s: int) -> Dict[str, float]:
        return bootstrap_ci(n=n, stat_fn=fn, iters=bootstrap_iters, seed=s) if n > 0 else {}

    return {
        "n": n,
        "em_base": float(em_b.mean()) if n else float("nan"),
        "em_intervention": float(em_i.mean()) if n else float("nan"),
        "em_delta": float((em_i - em_b).mean()) if n else float("nan"),
        "f1_base": float(f1_b.mean()) if n else float("nan"),
        "f1_intervention": float(f1_i.mean()) if n else float("nan"),
        "f1_delta": float((f1_i - f1_b).mean()) if n else float("nan"),
        "error_rate_base": float(1.0 - em_b.mean()) if n else float("nan"),
        "error_rate_intervention": float(1.0 - em_i.mean()) if n else float("nan"),
        "error_rate_delta": float((em_b - em_i).mean()) if n else float("nan"),
        "pct_answer_changed": float(ch.mean()) if n else float("nan"),
        "mcnemar": mcn,
        "bootstrap95_em_delta": _bs(lambda idx: float((em_i[idx] - em_b[idx]).mean()), seed + 1),
        "bootstrap95_f1_delta": _bs(lambda idx: float((f1_i[idx] - f1_b[idx]).mean()), seed + 2),
        "bootstrap95_pct_changed": _bs(lambda idx: float(ch[idx].mean()), seed + 3),
    }


def run_open_generation_intervention(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    base_raw: List[Dict[str, Any]],
    base_rows: List[HotpotSample],
    retrieval_heads: List[Tuple[int, int]],
    random_ret_heads: List[Tuple[int, int]],
    layer_to_top_dims: Dict[int, List[int]],
    layer_to_random_dims: Dict[int, List[int]],
    tri_support_types: Optional[Dict[str, str]],
    args: argparse.Namespace,
) -> Dict[str, Any]:
    """
    Open-generation causal intervention.
    Each condition generates fresh answers (greedy, max_new_tokens=open_gen_max_new_tokens)
    with hooks active during model.generate(). Reports EM, F1, % answer changed, McNemar.

    Subsets:
      - high_conf_wrong: top-20% confidence AND base-incorrect
      - evidence_confused: from tri_support_types
    """
    open_max = int(getattr(args, "open_gen_max_new_tokens", 8))
    open_size = int(getattr(args, "open_gen_sample_size", 300))
    bs_iters = int(getattr(args, "bootstrap_iters", 500))

    sub_raw = base_raw[: min(len(base_raw), open_size)]
    sub_ids = {str(r["id"]) for r in sub_raw}
    sub_rows = [r for r in base_rows if r.sample_id in sub_ids]

    # --- Subset 1: high-confidence wrong ---
    conf_arr = np.array([r.confidence for r in sub_rows], dtype=np.float64)
    if len(conf_arr) > 0:
        conf_thresh = float(np.percentile(conf_arr, 80.0))
        hcw_ids = {r.sample_id for r in sub_rows if r.confidence >= conf_thresh and r.correct == 0}
    else:
        hcw_ids = set()
    hcw_raw = [item for item in sub_raw if str(item["id"]) in hcw_ids]

    # --- Subset 2: evidence-confused ---
    confused_ids = {sid for sid, t in (tri_support_types or {}).items() if t == "evidence-confused"}
    confused_ids &= sub_ids
    confused_raw = [item for item in sub_raw if str(item["id"]) in confused_ids]

    subsets = [("all", sub_raw), ("high_conf_wrong", hcw_raw), ("evidence_confused", confused_raw)]

    # Generate base answers (no hooks) for all three subsets
    base_by_sid = {r.sample_id: r.response for r in sub_rows}
    base_answers_open: Dict[str, str] = {str(item["id"]): base_by_sid.get(str(item["id"]), "") for item in sub_raw}

    # Condition hooks
    def _ret_hooks() -> List[Any]:
        return _register_head_ablation_hooks(model, retrieval_heads)

    def _rand_ret_hooks() -> List[Any]:
        return _register_head_ablation_hooks(model, random_ret_heads)

    def _mlp_top_hooks() -> List[Any]:
        return _register_mlp_dim_mask_hooks(model, layer_to_top_dims)

    def _mlp_rand_hooks() -> List[Any]:
        return _register_mlp_dim_mask_hooks(model, layer_to_random_dims)

    conditions = [
        ("retrieval_ablation", _ret_hooks if retrieval_heads else None),
        ("random_retrieval_ablation", _rand_ret_hooks if random_ret_heads else None),
        ("mlp_top_mode", _mlp_top_hooks if layer_to_top_dims else None),
        ("mlp_random", _mlp_rand_hooks if layer_to_random_dims else None),
    ]

    results_per_condition: Dict[str, Any] = {}
    for cond_name, hooks_fn in conditions:
        cond_answers_all = _generate_answers_with_hooks(
            model=model,
            tokenizer=tokenizer,
            raw_samples=sub_raw,
            device=args.device,
            max_new_tokens=open_max,
            hooks_fn=hooks_fn,
        )
        cond_result: Dict[str, Any] = {}
        for subset_name, subset_raw in subsets:
            if not subset_raw:
                cond_result[subset_name] = {"n": 0}
                continue
            subset_base = {str(item["id"]): base_answers_open.get(str(item["id"]), "") for item in subset_raw}
            subset_int = {str(item["id"]): cond_answers_all.get(str(item["id"]), "") for item in subset_raw}
            cond_result[subset_name] = _open_gen_condition_stats(
                raw_subset=subset_raw,
                base_answers=subset_base,
                int_answers=subset_int,
                bootstrap_iters=bs_iters,
                seed=args.seed + abs(hash(cond_name + subset_name)) % 10000,
            )
        results_per_condition[cond_name] = cond_result

    return {
        "open_gen_max_new_tokens": open_max,
        "n_total": len(sub_raw),
        "n_high_conf_wrong": len(hcw_raw),
        "n_evidence_confused": len(confused_raw),
        "subsets": {"high_conf_wrong": list(hcw_ids), "evidence_confused": list(confused_ids)},
        "conditions": results_per_condition,
    }


def _make_supplementary_plots(
    length_scan_result: Optional[Dict[str, Any]],
    open_gen_result: Optional[Dict[str, Any]],
    out_dir: str,
    skip: bool,
) -> Dict[str, Optional[str]]:
    paths: Dict[str, Optional[str]] = {
        "fig_length_audit_slope": None,
        "fig_open_gen_retrieval": None,
        "fig_open_gen_mlp": None,
    }
    if skip or not HAS_MPL:
        return paths

    os.makedirs(out_dir, exist_ok=True)
    colors = {"high": "#2563EB", "medium": "#059669", "low": "#DC2626"}
    lstyles = {"front": "-", "middle": "--", "end": ":"}

    # --- Figure 1: Length audit + EM/error slope ---
    if length_scan_result:
        cond = length_scan_result.get("condition_metrics", {})
        audit = length_scan_result.get("density_audit", {})
        grid = length_scan_result.get("grid", {})
        lengths = sorted(set(grid.get("lengths", [])))
        densities = grid.get("densities", [])
        positions = grid.get("positions", [])

        fig, axes = plt.subplots(1, 2, figsize=(12, 4))

        # Left: actual context length by L, density
        ax = axes[0]
        for d in densities:
            actual_lens = []
            for L in lengths:
                ak = f"L{L}_rho{d}"
                v = audit.get(ak, {}).get("actual_length_words_mean", float("nan"))
                actual_lens.append(v)
            ax.plot(lengths, actual_lens, marker="o", color=colors.get(d, "gray"), label=f"density={d}")
        ax.plot(lengths, lengths, color="black", linestyle="--", alpha=0.4, label="L=L (budget)")
        ax.set_xlabel("Length budget L (words)")
        ax.set_ylabel("Actual context length (words)")
        ax.set_title("Manipulation audit: actual context length")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        # Right: error rate by L, density (averaged over positions), with lines per density
        ax2 = axes[1]
        for d in densities:
            for pos in positions:
                errs = []
                for L in lengths:
                    k = f"L{L}_rho{d}_pos{pos}"
                    v = cond.get(k, {}).get("error_rate", float("nan"))
                    errs.append(v)
                ax2.plot(
                    lengths, errs,
                    marker="o",
                    color=colors.get(d, "gray"),
                    linestyle=lstyles.get(pos, "-"),
                    alpha=0.7,
                    label=f"{d}/{pos}",
                )
        ax2.set_xlabel("Length budget L (words)")
        ax2.set_ylabel("Error rate")
        ax2.set_title("Error rate vs L by density×position")
        ax2.legend(fontsize=6, ncol=2)
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        f1 = os.path.join(out_dir, "fig_length_audit_slope.png")
        plt.savefig(f1, dpi=180, bbox_inches="tight")
        plt.close()
        paths["fig_length_audit_slope"] = f1

    # --- Figure 2: Open-gen retrieval intervention ---
    if open_gen_result:
        conds = open_gen_result.get("conditions", {})
        subset_names = ["all", "high_conf_wrong", "evidence_confused"]
        ret_conds = ["retrieval_ablation", "random_retrieval_ablation"]
        mlp_conds = ["mlp_top_mode", "mlp_random"]
        metrics_display = [("em_delta", "ΔEM"), ("f1_delta", "ΔF1"), ("pct_answer_changed", "% answer changed")]

        def _bar_group_plot(ax: Any, condition_names: List[str], subset_label: str, metric_key: str, metric_display: str) -> None:
            x = np.arange(len(condition_names))
            vals = []
            cis_lo = []
            cis_hi = []
            for cn in condition_names:
                sub_data = conds.get(cn, {}).get(subset_label, {})
                v = sub_data.get(metric_key, 0.0)
                vals.append(float(v) if v is not None else 0.0)
                bs_key = f"bootstrap95_{metric_key}"
                if metric_key == "pct_answer_changed":
                    bs_key = "bootstrap95_pct_changed"
                elif metric_key in ("em_delta", "f1_delta"):
                    bs_key = f"bootstrap95_{metric_key}"
                bs = sub_data.get(bs_key, {})
                if bs and isinstance(bs, dict):
                    ci_lo = float(bs.get("ci_low", v))
                    ci_hi = float(bs.get("ci_high", v))
                else:
                    ci_lo = ci_hi = float(v) if v is not None else 0.0
                cis_lo.append(abs(float(v) - ci_lo))
                cis_hi.append(abs(ci_hi - float(v)))
            bar_colors = ["#2563EB", "#9CA3AF"][:len(condition_names)]
            bars = ax.bar(x, vals, color=bar_colors, alpha=0.75)
            ax.errorbar(x, vals, yerr=[cis_lo, cis_hi], fmt="none", color="black", capsize=4)
            ax.axhline(0, color="black", linewidth=0.8, linestyle="-")
            ax.set_xticks(x)
            ax.set_xticklabels([c.replace("_", "\n") for c in condition_names], fontsize=7)
            ax.set_ylabel(metric_display)
            ax.set_title(f"{metric_display} ({subset_label.replace('_', ' ')})", fontsize=8)
            ax.grid(axis="y", alpha=0.3)

        for plot_idx, (cond_list, fig_key) in enumerate([
            (ret_conds, "fig_open_gen_retrieval"),
            (mlp_conds, "fig_open_gen_mlp"),
        ]):
            fig, axes = plt.subplots(len(metrics_display), len(subset_names), figsize=(12, 9))
            for col, sname in enumerate(subset_names):
                for row, (mkey, mdisp) in enumerate(metrics_display):
                    _bar_group_plot(axes[row, col], cond_list, sname, mkey, mdisp)
            plt.suptitle("Retrieval head ablation" if plot_idx == 0 else "Late MLP intervention", fontsize=10)
            plt.tight_layout()
            fpath = os.path.join(out_dir, f"{fig_key}.png")
            plt.savefig(fpath, dpi=180, bbox_inches="tight")
            plt.close()
            paths[fig_key] = fpath

    return paths


def _make_plots(samples: List[HotpotSample], out_dir: str, skip: bool) -> Dict[str, Optional[str]]:
    paths = {
        "fig_rho_sup_box": None,
        "fig_ipr_sup_box": None,
        "fig_ipr_dist_box": None,
        "fig_ipr_gen_box": None,
        "fig_ots_high_conf_box": None,
    }
    if skip or not HAS_MPL:
        return paths

    os.makedirs(out_dir, exist_ok=True)
    y = np.array([1 - s.correct for s in samples], dtype=np.int32)
    rho = np.array([s.rho_sup for s in samples], dtype=np.float64)
    ipr_sup = np.array([s.ipr_sup for s in samples], dtype=np.float64)
    ipr_dist = np.array([s.ipr_dist for s in samples], dtype=np.float64)
    ipr_gen = np.array([s.ipr_gen for s in samples], dtype=np.float64)
    ots = np.array([s.ots for s in samples], dtype=np.float64)
    conf = np.array([s.confidence for s in samples], dtype=np.float64)

    # 1) rho_sup correct vs incorrect
    f1 = os.path.join(out_dir, "fig_rho_sup_correct_incorrect.png")
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.boxplot([rho[y == 0], rho[y == 1]], labels=["Correct", "Incorrect"], showfliers=False)
    ax.set_ylabel("rho_sup")
    ax.set_title("Support Lookback Ratio by correctness")
    plt.tight_layout()
    plt.savefig(f1, dpi=180, bbox_inches="tight")
    plt.close()
    paths["fig_rho_sup_box"] = f1

    # 2) IPR_sup correct vs incorrect
    f2 = os.path.join(out_dir, "fig_ipr_sup_correct_incorrect.png")
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.boxplot([ipr_sup[y == 0], ipr_sup[y == 1]], labels=["Correct", "Incorrect"], showfliers=False)
    ax.set_ylabel("IPR_sup")
    ax.set_title("Support-localization by correctness")
    plt.tight_layout()
    plt.savefig(f2, dpi=180, bbox_inches="tight")
    plt.close()
    paths["fig_ipr_sup_box"] = f2

    # 3) IPR_dist correct vs incorrect
    f3 = os.path.join(out_dir, "fig_ipr_dist_correct_incorrect.png")
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.boxplot([ipr_dist[y == 0], ipr_dist[y == 1]], labels=["Correct", "Incorrect"], showfliers=False)
    ax.set_ylabel("IPR_dist")
    ax.set_title("Distractor localization by correctness")
    plt.tight_layout()
    plt.savefig(f3, dpi=180, bbox_inches="tight")
    plt.close()
    paths["fig_ipr_dist_box"] = f3

    # 4) IPR_gen correct vs incorrect
    f4 = os.path.join(out_dir, "fig_ipr_gen_correct_incorrect.png")
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.boxplot([ipr_gen[y == 0], ipr_gen[y == 1]], labels=["Correct", "Incorrect"], showfliers=False)
    ax.set_ylabel("IPR_gen")
    ax.set_title("Generated-history localization by correctness")
    plt.tight_layout()
    plt.savefig(f4, dpi=180, bbox_inches="tight")
    plt.close()
    paths["fig_ipr_gen_box"] = f4

    # 5) OTS in high-confidence subset
    f5 = os.path.join(out_dir, "fig_ots_high_conf_correct_incorrect.png")
    tau = np.percentile(conf, 80.0)
    mask = conf > tau
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.boxplot([ots[(y == 0) & mask], ots[(y == 1) & mask]], labels=["Correct", "Incorrect"], showfliers=False)
    ax.set_ylabel("OTS")
    ax.set_title("Off-Support Trap Score in high-confidence subset")
    plt.tight_layout()
    plt.savefig(f5, dpi=180, bbox_inches="tight")
    plt.close()
    paths["fig_ots_high_conf_box"] = f5
    return paths


def evaluate_samples(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    raw_samples: List[Dict],
    device: str,
    max_new_tokens: int,
    max_length: int,
    fixed_responses: Optional[Dict[str, str]] = None,
    forward_kwargs: Optional[Dict[str, Any]] = None,
) -> List[HotpotSample]:
    rows: List[HotpotSample] = []
    # Empty CUDA cache periodically to combat fragmentation when long prompts
    # (e.g. MuSiQue, max_length=6144) cause large transient attn_weights tensors.
    _empty_every = 8
    for _i, item in enumerate(tqdm(raw_samples, desc="Evaluate samples")):
        if torch.cuda.is_available() and (_i % _empty_every == 0):
            torch.cuda.empty_cache()
        if fixed_responses is not None and str(item["id"]) in fixed_responses:
            response = fixed_responses[str(item["id"])]
        else:
            response = _generate_answer(
                model=model,
                tokenizer=tokenizer,
                prompt=item["prompt"],
                device=device,
                max_new_tokens=max_new_tokens,
            )
        metrics = compute_metrics_for_generated_answer(
            model=model,
            tokenizer=tokenizer,
            prompt=item["prompt"],
            prompt_support_spans=item["prompt_support_spans"],
            prompt_dist_same_spans=item["prompt_dist_same_spans"],
            prompt_dist_cross_spans=item["prompt_dist_cross_spans"],
            response=response,
            device=device,
            max_length=max_length,
            forward_kwargs=forward_kwargs,
        )
        if metrics is None:
            continue
        (
            confidence,
            entropy,
            rho_sup,
            ipr_sup,
            ipr_dist_same,
            ipr_dist_cross,
            ipr_dist,
            ipr_gen,
            ipr_off,
        ) = metrics
        # Soft (containment) match — chat-tuned 7B models add suffixes like
        # "(AMU)", trailing periods, full-sentence paraphrases that fail
        # SQuAD-style EM but are semantically correct. This is the standard
        # multihop-QA convention and makes error_rate / scc_error_rate consistent.
        correct = soft_match(response, item["answer"])
        rows.append(
            HotpotSample(
                sample_id=str(item["id"]),
                question=item["question"],
                answer=item["answer"],
                prompt=item["prompt"],
                prompt_support_spans=item["prompt_support_spans"],
                response=response,
                correct=correct,
                confidence=confidence,
                entropy=entropy,
                rho_sup=rho_sup,
                ipr_sup=ipr_sup,
                ipr_dist_same=ipr_dist_same,
                ipr_dist_cross=ipr_dist_cross,
                ipr_dist=ipr_dist,
                ipr_gen=ipr_gen,
                ipr_off=ipr_off,
                one_minus_rho_sup=1.0 - rho_sup,
                sfs=0.0,
                ots=0.0,
                dts=0.0,
            )
        )
    if not rows:
        return rows

    one_minus_rho = np.array([r.one_minus_rho_sup for r in rows], dtype=np.float64)
    rho_sup = np.array([r.rho_sup for r in rows], dtype=np.float64)
    ipr_sup = np.array([r.ipr_sup for r in rows], dtype=np.float64)
    ipr_dist = np.array([r.ipr_dist for r in rows], dtype=np.float64)
    ipr_off = np.array([r.ipr_off for r in rows], dtype=np.float64)
    sfs = zscore(rho_sup) + zscore(ipr_sup)
    ots = zscore(one_minus_rho) + zscore(ipr_off)
    dts = zscore(one_minus_rho) + zscore(ipr_dist)
    for i, r in enumerate(rows):
        r.sfs = float(sfs[i])
        r.ots = float(ots[i])
        r.dts = float(dts[i])
    return rows


def run_external_validation(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    args: argparse.Namespace,
) -> Dict[str, object]:
    ext_raw = load_hotpot_short_samples(
        sample_size=args.external_sample_size,
        seed=args.seed + 333,
        short_answer_max_words=args.short_answer_max_words,
        support_bias_tag=None,
        distractor_suppression_tag=None,
        dataset_config=args.external_dataset_config,
    )
    ext_rows = evaluate_samples(
        model=model,
        tokenizer=tokenizer,
        raw_samples=ext_raw,
        device=args.device,
        max_new_tokens=args.max_new_tokens,
        max_length=args.max_length,
    )
    if not ext_rows:
        return {"error": "External validation produced zero valid samples."}
    ext_exp1 = run_experiment_1(ext_rows)
    conf = np.array([s.confidence for s in ext_rows], dtype=np.float64)
    ext_exp2 = run_experiment_2_for_mask(
        samples=ext_rows,
        mask=high_confidence_mask_top_percent(conf, args.high_conf_top_percent),
        bootstrap_iters=args.bootstrap_iters,
        seed=args.seed + 444,
    )
    return {
        "dataset_config": args.external_dataset_config,
        "n_samples": len(ext_rows),
        "single_variable_direction": {
            "rho_sup_diff_incorrect_minus_correct": ext_exp1.get("rho_sup_mean_diff_incorrect_minus_correct"),
            "ipr_sup_diff_incorrect_minus_correct": ext_exp1.get("ipr_sup_mean_diff_incorrect_minus_correct"),
            "ipr_dist_diff_incorrect_minus_correct": ext_exp1.get("ipr_dist_mean_diff_incorrect_minus_correct"),
            "ipr_gen_diff_incorrect_minus_correct": ext_exp1.get("ipr_gen_mean_diff_incorrect_minus_correct"),
        },
        "high_conf_auroc": ext_exp2,
    }


def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    try:
        top_list = [float(x.strip()) for x in args.high_conf_top_percent_list.split(",") if x.strip()]
    except Exception as exc:
        raise ValueError("--high_conf_top_percent_list must be comma-separated floats, e.g., 20,30,40") from exc
    if not top_list:
        raise ValueError("--high_conf_top_percent_list produced empty list")
    _ = [int(x.strip()) for x in args.length_grid.split(",") if x.strip()]
    _ = [x.strip() for x in args.density_grid.split(",") if x.strip()]
    _ = [x.strip() for x in args.position_grid.split(",") if x.strip()]

    print(f"Loading model: {args.model_name}")
    model, tokenizer = load_model_and_tokenizer(
        args.model_name, args.device, args.torch_dtype
    )

    dataset_label = getattr(args, "dataset", "hotpot")
    print(f"Loading {dataset_label} short-answer subset...")
    base_raw = _load_dataset_samples(args)
    print(f"Loaded base samples: {len(base_raw)}")

    base_rows = evaluate_samples(
        model=model,
        tokenizer=tokenizer,
        raw_samples=base_raw,
        device=args.device,
        max_new_tokens=args.max_new_tokens,
        max_length=args.max_length,
    )
    if not base_rows:
        raise RuntimeError("No valid base samples after generation/metric computation.")

    exp1 = run_experiment_1(base_rows)
    conf_vec = np.array([s.confidence for s in base_rows], dtype=np.float64)

    exp2_sensitivity: Dict[str, Dict[str, float]] = {}
    for top_p in top_list:
        mask = high_confidence_mask_top_percent(conf_vec, top_p)
        exp2_sensitivity[f"top_{int(top_p)}"] = run_experiment_2_for_mask(
            samples=base_rows,
            mask=mask,
            bootstrap_iters=args.bootstrap_iters,
            seed=args.seed + int(top_p) * 10,
        )
    thr_mask = high_confidence_mask_threshold(conf_vec, args.high_conf_threshold)
    exp2_threshold = run_experiment_2_for_mask(
        samples=base_rows,
        mask=thr_mask,
        bootstrap_iters=args.bootstrap_iters,
        seed=args.seed + 777,
    )

    results: Dict[str, object] = {
        "setup": {
            "dataset": f"{dataset_label}_{getattr(args,'dataset_config','distractor')}_validation",
            "sample_size_requested": args.sample_size,
            "sample_size_used": len(base_rows),
            "short_answer_max_words": args.short_answer_max_words,
            "model_name": args.model_name,
            "bootstrap_iters": args.bootstrap_iters,
            "high_conf_top_percent": args.high_conf_top_percent,
            "high_conf_top_percent_list": top_list,
            "high_conf_threshold": args.high_conf_threshold,
        },
        "experiment_1_single_variable": exp1,
        "experiment_2_high_confidence_sensitivity": exp2_sensitivity,
        "experiment_2_high_confidence_threshold": exp2_threshold,
    }

    tri_support_types: Optional[Dict[str, str]] = None
    if args.run_tri_support:
        print("Running tri-support experiment: S+ / S- / S0 ...")
        tri_result = run_tri_support_experiment(
            model=model,
            tokenizer=tokenizer,
            base_raw=base_raw,
            args=args,
        )
        tri_support_types = tri_result.pop("sample_type_map", None)
        results["experiment_4_tri_support"] = tri_result

    if args.run_length_scan:
        print("Running length x density x position scan ...")
        results["experiment_5_length_density_position"] = run_length_scan_experiment(
            model=model,
            tokenizer=tokenizer,
            base_raw=base_raw,
            args=args,
        )

    if args.run_intervention:
        print("Running support-bias intervention pass...")
        support_raw = _load_dataset_samples(args, support_bias_tag=args.support_bias_tag)
        support_rows = evaluate_samples(
            model=model,
            tokenizer=tokenizer,
            raw_samples=support_raw,
            device=args.device,
            max_new_tokens=args.max_new_tokens,
            max_length=args.max_length,
        )

        print("Running distractor-suppression intervention pass...")
        distractor_raw = _load_dataset_samples(
            args, distractor_suppression_tag=args.distractor_suppression_tag
        )
        distractor_rows = evaluate_samples(
            model=model,
            tokenizer=tokenizer,
            raw_samples=distractor_raw,
            device=args.device,
            max_new_tokens=args.max_new_tokens,
            max_length=args.max_length,
        )
        base_s, supp_s = _align_by_id(base_rows, support_rows)
        base_d, dist_s = _align_by_id(base_rows, distractor_rows)

        exp3_support = (
            run_experiment_3(
                base_samples=base_s,
                intervention_samples=supp_s,
                high_conf_top_percent=args.high_conf_top_percent,
                bootstrap_iters=args.bootstrap_iters,
                seed=args.seed + 9001,
            )
            if base_s and supp_s
            else {"error": "No aligned samples for support-bias run."}
        )
        exp3_distractor = (
            run_experiment_3(
                base_samples=base_d,
                intervention_samples=dist_s,
                high_conf_top_percent=args.high_conf_top_percent,
                bootstrap_iters=args.bootstrap_iters,
                seed=args.seed + 9002,
            )
            if base_d and dist_s
            else {"error": "No aligned samples for distractor-suppression run."}
        )
        results["experiment_3_bidirectional_intervention"] = {
            "support_bias_vs_base": exp3_support,
            "distractor_suppression_vs_base": exp3_distractor,
        }

    retrieval_heads_for_opgen: List[Tuple[int, int]] = []
    random_ret_heads_for_opgen: List[Tuple[int, int]] = []
    if args.run_head_ablation:
        print("Running retrieval-head ablation ...")
        abl_result = run_head_ablation_experiment(
            model=model,
            tokenizer=tokenizer,
            base_raw=base_raw,
            base_rows=base_rows,
            args=args,
        )
        results["experiment_6_head_ablation"] = abl_result
        retrieval_heads_for_opgen = [
            (d["layer"], d["head"]) for d in abl_result.get("retrieval_heads", [])
        ]
        random_ret_heads_for_opgen = [
            (d["layer"], d["head"]) for d in abl_result.get("random_heads", [])
        ]

    layer_to_top_dims_for_opgen: Dict[int, List[int]] = {}
    layer_to_random_dims_for_opgen: Dict[int, List[int]] = {}
    if args.run_mlp_intervention:
        print("Running MLP overwrite-mode intervention (top-mode / signed / matched-random) ...")
        mlp_result = run_mlp_intervention_experiment(
            model=model,
            tokenizer=tokenizer,
            base_raw=base_raw,
            base_rows=base_rows,
            tri_support_types=tri_support_types,
            args=args,
        )
        results["experiment_7_mlp_mode_intervention"] = mlp_result
        layer_to_top_dims_for_opgen = {
            int(k): v for k, v in mlp_result.get("top_dims_per_layer", {}).items()
        }
        layer_to_random_dims_for_opgen = {
            int(k): v for k, v in mlp_result.get("random_dims_per_layer", {}).items()
        }

    if args.run_open_gen_intervention:
        print("Running Experiment B: open-generation causal intervention ...")
        results["experiment_b_open_gen_intervention"] = run_open_generation_intervention(
            model=model,
            tokenizer=tokenizer,
            base_raw=base_raw,
            base_rows=base_rows,
            retrieval_heads=retrieval_heads_for_opgen,
            random_ret_heads=random_ret_heads_for_opgen,
            layer_to_top_dims=layer_to_top_dims_for_opgen,
            layer_to_random_dims=layer_to_random_dims_for_opgen,
            tri_support_types=tri_support_types,
            args=args,
        )

    if args.run_external_validation:
        print("Running external validation...")
        results["experiment_e_external_validation"] = run_external_validation(
            model=model,
            tokenizer=tokenizer,
            args=args,
        )

    plot_paths = _make_plots(base_rows, args.output_dir, args.skip_plots)
    supp_plots = _make_supplementary_plots(
        length_scan_result=results.get("experiment_5_length_density_position"),
        open_gen_result=results.get("experiment_b_open_gen_intervention"),
        out_dir=args.output_dir,
        skip=args.skip_plots,
    )
    plot_paths.update(supp_plots)
    results["plots"] = plot_paths

    per_sample_file = os.path.join(args.output_dir, "hotpot_stip_per_sample.jsonl")
    with open(per_sample_file, "w", encoding="utf-8") as f:
        for r in base_rows:
            f.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")

    summary_file = os.path.join(args.output_dir, "hotpot_stip_summary.json")
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print("\nDone.")
    print(f"Per-sample: {per_sample_file}")
    print(f"Summary:    {summary_file}")
    if args.run_intervention:
        print("Interventions: support-bias and distractor-suppression prompt variants.")


if __name__ == "__main__":
    main()
