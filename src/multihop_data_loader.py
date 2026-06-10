"""
Universal multi-hop QA data loader.

Normalizes HotpotQA, 2WikiMultihopQA, and MuSiQue to a shared format:

    {
        "id":               str,
        "question":         str,
        "answer":           str,            # short (≤ max_words words)
        "context":          [[title, [sent0, sent1, …]], …],
        "supporting_facts": [[title, sent_idx], …],
        "dataset":          "hotpot" | "2wikimultihop" | "musique",
    }

Usage:
    from multihop_data_loader import load_samples
    items = load_samples("2wikimultihop", sample_size=500, seed=42)
"""

from __future__ import annotations

import os
import re
import random
import string
from typing import Any, Dict, List, Optional, Tuple


# ── text helpers ──────────────────────────────────────────────────────────────

def _split_sentences(text: str) -> List[str]:
    """Lightweight sentence splitter that handles typical encyclopedia prose."""
    # Respect abbreviations by requiring capital after boundary
    parts = re.split(r'(?<=[.!?])\s+(?=[A-Z\d])', text.strip())
    # Also split on explicit newlines
    result: List[str] = []
    for p in parts:
        for line in p.split("\n"):
            s = line.strip()
            if s:
                result.append(s)
    return result if result else ([text.strip()] if text.strip() else [])


def _normalize_answer(ans: str) -> str:
    return ans.strip()


def _is_short_answer(ans: str, max_words: int = 5) -> bool:
    return 1 <= len(ans.split()) <= max_words


# ── prompt builder ────────────────────────────────────────────────────────────

def _build_prompt_fields(item: Dict[str, Any]) -> Dict[str, Any]:
    """
    Build the same prompt + span fields that load_hotpot_short_samples produces.
    Requires 'context' and 'supporting_facts' in the canonical list-of-pairs format.
    Mutates and returns the item dict.
    """
    from hotpot_support_experiment import (
        _build_hotpot_context_and_support_spans,
        build_hotpot_prompt,
    )

    context = item.get("context", [])
    sf_list = item.get("supporting_facts", [])

    # Unpack to parallel lists expected by _build_hotpot_context_and_support_spans
    context_titles: List[str] = [pair[0] for pair in context]
    context_sentences: List[List[str]] = [list(pair[1]) for pair in context]
    support_facts: Dict[Tuple[str, int], int] = {
        (title, int(sid)): 1 for title, sid in sf_list
    }

    context_text, support_spans, dist_same_spans, dist_cross_spans = (
        _build_hotpot_context_and_support_spans(
            context_titles=context_titles,
            context_sentences=context_sentences,
            support_facts=support_facts,
        )
    )
    prompt = build_hotpot_prompt(question=item["question"], context_text=context_text)

    doc_prefix = (
        "Answer the question using the provided documents.\n"
        "Give a short answer only.\n"
        "If unsure, output your best short answer.\n\n"
        "Documents:\n"
    )
    offset = len(doc_prefix)
    item["prompt"]               = prompt
    item["prompt_support_spans"]    = [(offset + s, offset + e) for s, e in support_spans]
    item["prompt_dist_same_spans"]  = [(offset + s, offset + e) for s, e in dist_same_spans]
    item["prompt_dist_cross_spans"] = [(offset + s, offset + e) for s, e in dist_cross_spans]
    item["context_titles"]    = context_titles
    item["context_sentences"] = context_sentences
    item["support_facts"]     = [(t, int(s)) for t, s in sf_list]
    return item


# ── per-dataset normalizers ───────────────────────────────────────────────────

def normalize_hotpot_sample(item: Dict[str, Any]) -> Dict[str, Any]:
    """HotpotQA already uses the canonical format."""
    return {
        "id":               str(item.get("_id", item.get("id", ""))),
        "question":         item["question"],
        "answer":           _normalize_answer(item["answer"]),
        "context":          item["context"],          # [[title, [s0,…]], …]
        "supporting_facts": item["supporting_facts"], # [[title, idx], …]
        "dataset":          "hotpot",
    }


def normalize_2wiki_sample(item: Dict[str, Any]) -> Dict[str, Any]:
    """
    Normalize a framolfese/2WikiMultihopQA item.

    HuggingFace stores parallel lists as dicts, so:
        context          = {'title': [...], 'sentences': [[s0,s1,...], ...]}
        supporting_facts = {'title': [...], 'sent_id': [...]}
    Convert both to canonical list-of-pairs.
    """
    # ── context ───────────────────────────────────────────────────────────────
    raw_ctx = item["context"]
    if isinstance(raw_ctx, dict):
        titles         = raw_ctx.get("title", [])
        sentences_list = raw_ctx.get("sentences", [])
        context = [[t, list(s)] for t, s in zip(titles, sentences_list)]
    else:
        context = raw_ctx  # already list-of-pairs (e.g. from a local JSON dump)

    # ── supporting_facts ──────────────────────────────────────────────────────
    raw_sf = item["supporting_facts"]
    if isinstance(raw_sf, dict):
        sf_titles  = raw_sf.get("title", [])
        sf_sent_ids = raw_sf.get("sent_id", [])
        supporting_facts = [[t, int(i)] for t, i in zip(sf_titles, sf_sent_ids)]
    else:
        supporting_facts = raw_sf

    return {
        "id":               str(item.get("_id", item.get("id", ""))),
        "question":         item["question"],
        "answer":           _normalize_answer(item["answer"]),
        "context":          context,
        "supporting_facts": supporting_facts,
        "dataset":          "2wikimultihop",
    }


def normalize_musique_sample(item: Dict[str, Any]) -> Dict[str, Any]:
    """
    Normalize a bdsaglam/musique item.

    Schema (confirmed from HF):
        paragraphs: [{'idx': int, 'title': str, 'paragraph_text': str,
                       'is_supporting': bool}, ...]
        answerable: bool   — MUST be True to use this sample
    """
    # Reject unanswerable items at normalization time
    if not item.get("answerable", True):
        return {}  # caller will skip empty dicts

    paragraphs = item.get("paragraphs", [])
    context: List[List] = []
    supporting_facts: List[List] = []

    for para in paragraphs:
        title = para.get("title") or f"Para_{para.get('idx', len(context))}"
        # bdsaglam/musique uses 'paragraph_text'; fall back to 'body' for other versions
        body  = para.get("paragraph_text", para.get("body", ""))
        sents = _split_sentences(body)
        context.append([title, sents])
        if para.get("is_supporting", False):
            supporting_facts.append([title, 0])

    answer = _normalize_answer(
        item.get("answer", item.get("answer_alias", ""))
    )
    return {
        "id":               str(item.get("id", "")),
        "question":         item["question"],
        "answer":           answer,
        "context":          context,
        "supporting_facts": supporting_facts,
        "dataset":          "musique",
    }


# ── dataset-specific loaders ──────────────────────────────────────────────────

_2WIKI_HF_IDS = [
    "framolfese/2WikiMultihopQA",   # primary (confirmed working)
    "2wikimultihop",
    "facebook/2wikimqa",
    "wikimultihopqa",
]

_MUSIQUE_HF_IDS = [
    "bdsaglam/musique",             # primary (confirmed working)
    "musique",
    "microsoft/musique",
    "MuSiQue/musique",
]


def _try_load_hf(hf_ids: List[str], **kwargs) -> Any:
    """Try HuggingFace dataset IDs in order, return first successful load."""
    from datasets import load_dataset  # type: ignore
    # trust_remote_code is deprecated for Parquet-based datasets; try without it first
    last_err = RuntimeError("No dataset IDs tried")
    for hf_id in hf_ids:
        for trust in (False, True):
            try:
                kw = dict(kwargs)
                if trust:
                    kw["trust_remote_code"] = True
                ds = load_dataset(hf_id, **kw)
                print(f"[multihop_data_loader] Loaded from HuggingFace: '{hf_id}'")
                return ds
            except Exception as e:
                last_err = e
    raise RuntimeError(
        f"Could not load dataset from any of {hf_ids}. "
        f"Last error: {last_err}. "
        "Set HF_DATASETS_OFFLINE=1 and place the dataset on disk, "
        "or pass a local directory path via --dataset_path."
    )


def _select_split(ds: Any) -> Any:
    """Return validation split if available, otherwise train."""
    for split in ("validation", "dev", "train"):
        if split in ds:
            return list(ds[split])
    # Fallback: first available split
    return list(ds[next(iter(ds))])


def _filter_and_normalize(
    raw_items: List[Dict],
    normalizer,
    max_words: int,
    sample_size: int,
    seed: int,
    oversample_factor: int = 4,
) -> List[Dict]:
    rng = random.Random(seed)
    rng.shuffle(raw_items)
    normalized: List[Dict] = []
    for item in raw_items:
        if len(normalized) >= sample_size * oversample_factor:
            break
        try:
            norm = normalizer(item)
        except Exception:
            continue
        if not norm:  # empty dict = rejected (e.g. unanswerable MuSiQue sample)
            continue
        if not norm.get("answer") or not norm.get("context") or not norm.get("supporting_facts"):
            continue
        if not _is_short_answer(norm["answer"], max_words):
            continue
        try:
            _build_prompt_fields(norm)
        except Exception:
            continue  # skip samples where prompt construction fails
        normalized.append(norm)
    rng.shuffle(normalized)
    return normalized[:sample_size]


def _load_2wiki(
    sample_size: int,
    seed: int,
    max_words: int,
    dataset_path: Optional[str] = None,
) -> List[Dict]:
    if dataset_path and os.path.isdir(dataset_path):
        from datasets import load_from_disk  # type: ignore
        ds = load_from_disk(dataset_path)
    else:
        ds = _try_load_hf(_2WIKI_HF_IDS)
    raw = _select_split(ds)
    return _filter_and_normalize(raw, normalize_2wiki_sample, max_words, sample_size, seed)


def _load_musique(
    sample_size: int,
    seed: int,
    max_words: int,
    dataset_path: Optional[str] = None,
) -> List[Dict]:
    if dataset_path and os.path.isdir(dataset_path):
        from datasets import load_from_disk  # type: ignore
        ds = load_from_disk(dataset_path)
    else:
        ds = _try_load_hf(_MUSIQUE_HF_IDS)
    raw = _select_split(ds)
    return _filter_and_normalize(raw, normalize_musique_sample, max_words, sample_size, seed)


# ── unified public API ────────────────────────────────────────────────────────

SUPPORTED_DATASETS = ("hotpot", "2wikimultihop", "musique")


def load_samples(
    dataset_name: str,
    sample_size: int = 500,
    seed: int = 42,
    short_answer_max_words: int = 5,
    dataset_path: Optional[str] = None,
    # HotpotQA-specific passthrough
    dataset_config: str = "distractor",
    support_bias_tag: Optional[str] = None,
    distractor_suppression_tag: Optional[str] = None,
) -> List[Dict]:
    """
    Load and normalize multi-hop QA samples for the requested dataset.

    Args:
        dataset_name:   "hotpot" | "2wikimultihop" | "musique"
        sample_size:    number of samples to return
        seed:           RNG seed for shuffling
        short_answer_max_words: filter threshold (answers must be ≤ this many words)
        dataset_path:   optional local directory (for HF save_to_disk caches)
        dataset_config: HotpotQA-only config flag
        support_bias_tag:       HotpotQA-only tag for prompt bias
        distractor_suppression_tag: HotpotQA-only tag
    """
    if dataset_name == "hotpot":
        from hotpot_support_experiment import load_hotpot_short_samples
        if not (dataset_config or "").strip():
            dataset_config = "distractor"
        return load_hotpot_short_samples(
            sample_size=sample_size,
            seed=seed,
            short_answer_max_words=short_answer_max_words,
            support_bias_tag=support_bias_tag,
            distractor_suppression_tag=distractor_suppression_tag,
            dataset_config=dataset_config,
        )
    elif dataset_name == "2wikimultihop":
        return _load_2wiki(sample_size, seed, short_answer_max_words, dataset_path)
    elif dataset_name == "musique":
        return _load_musique(sample_size, seed, short_answer_max_words, dataset_path)
    else:
        raise ValueError(
            f"Unknown dataset '{dataset_name}'. "
            f"Supported: {SUPPORTED_DATASETS}"
        )


def dataset_display_name(dataset_name: str) -> str:
    return {
        "hotpot":        "HotpotQA",
        "2wikimultihop": "2WikiMultihopQA",
        "musique":       "MuSiQue",
    }.get(dataset_name, dataset_name)


# ── dataset compatibility check ───────────────────────────────────────────────

def check_sample_compatibility(samples: List[Dict], dataset_name: str) -> None:
    """
    Verify that normalized samples have all required fields and print a
    short compatibility report.
    """
    required = {"id", "question", "answer", "context", "supporting_facts", "dataset"}
    n_ok = n_bad = 0
    for s in samples[:20]:
        missing = required - set(s.keys())
        if missing:
            print(f"  WARNING: sample {s.get('id','')} missing fields: {missing}")
            n_bad += 1
        else:
            n_ok += 1
    n_with_context = sum(1 for s in samples if s.get("context"))
    n_with_sf = sum(1 for s in samples if s.get("supporting_facts"))
    n_short = sum(1 for s in samples if _is_short_answer(s.get("answer", ""), 5))
    print(
        f"[{dataset_display_name(dataset_name)}] {len(samples)} samples | "
        f"have_context={n_with_context} | have_sf={n_with_sf} | "
        f"short_ans={n_short} | field_ok={n_ok}/20 bad={n_bad}/20"
    )
