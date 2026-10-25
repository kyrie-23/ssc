"""
Universal QA data loader.

Normalizes HotpotQA, 2WikiMultihopQA, MuSiQue, CounterFact, and
Knowledge Conflict / ConflictQA to a shared format:

    {
        "id":               str,
        "question":         str,
        "answer":           str,            # short (≤ max_words words)
        "context":          [[title, [sent0, sent1, …]], …],
        "supporting_facts": [[title, sent_idx], …],
        "dataset":          "hotpot" | "2wikimultihop" | "musique" |
                            "counterfact" | "knowledge_conflict",
    }

Usage:
    from multihop_data_loader import load_samples
    items = load_samples("counterfact", sample_size=500, seed=42)
"""

from __future__ import annotations

import json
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


def _norm(ans: str) -> str:
    s = re.sub(r"\b(a|an|the)\b", " ", str(ans).lower())
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def _is_short_answer(ans: str, max_words: int = 5) -> bool:
    return 1 <= len(ans.split()) <= max_words


def _strip_answer_text(ans: Any) -> str:
    s = str(ans or "").strip()
    s = re.sub(r"\s+", " ", s)
    return s.strip(" \t\r\n\"'`.,;:")


def _make_single_evidence_sample(
    sample_id: str,
    question: str,
    answer: str,
    counter_answer: str,
    dataset_name: str,
    evidence_sentence: Optional[str] = None,
    meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Normalize single-hop conflict rows into the multi-hop prompt contract."""
    answer = _strip_answer_text(answer)
    counter_answer = _strip_answer_text(counter_answer)
    q = str(question or "").strip()
    if evidence_sentence is None:
        evidence_sentence = f'Evidence states that the answer to "{q}" is {answer}.'
    item: Dict[str, Any] = {
        "id": str(sample_id),
        "question": q,
        "answer": answer,
        "counter_answer": counter_answer,
        "context": [["Evidence", [str(evidence_sentence).strip()]]],
        "supporting_facts": [["Evidence", 0]],
        "dataset": dataset_name,
        "metadata": dict(meta or {}),
    }
    return _build_prompt_fields(item)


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


# -- single-hop knowledge-conflict loaders ------------------------------------

_COUNTERFACT_URL = "https://rome.baulab.info/data/dsets/counterfact.json"


def _repo_root() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))


def _read_json_or_jsonl(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        first = ""
        while True:
            ch = f.read(1)
            if not ch or not ch.isspace():
                first = ch
                break
        f.seek(0)
        if first == "[":
            data = json.load(f)
            return list(data)
        return [json.loads(line) for line in f if line.strip()]


def _download_url(url: str, dest: str) -> str:
    import urllib.request

    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    print(f"[multihop_data_loader] downloading {url} -> {dest}")
    urllib.request.urlretrieve(url, dest)
    return dest


def _resolve_counterfact_path(dataset_path: Optional[str]) -> str:
    candidates: List[str] = []
    if dataset_path:
        if os.path.isdir(dataset_path):
            candidates.append(os.path.join(dataset_path, "counterfact.json"))
        else:
            candidates.append(dataset_path)
    env_path = os.environ.get("SSC_COUNTERFACT_PATH") or os.environ.get("COUNTERFACT_PATH")
    if env_path:
        candidates.append(env_path)
    root = _repo_root()
    candidates.extend([
        os.path.join(root, "data", "counterfact.json"),
        os.path.abspath(os.path.join(root, os.pardir, "conflict-geometry-v2", "data", "counterfact.json")),
    ])
    for pth in candidates:
        if pth and os.path.isfile(pth):
            return pth
    return _download_url(_COUNTERFACT_URL, os.path.join(root, "data", "counterfact.json"))


def _fill_counterfact_prompt(template: str, subject: str) -> str:
    template = str(template or "").strip()
    subject = str(subject or "").strip()
    try:
        if "{}" in template:
            return template.format(subject).strip()
        if "{S}" in template:
            return template.replace("{S}", subject).strip()
    except Exception:
        pass
    return f"{template} {subject}".strip()


def _load_counterfact(
    sample_size: int,
    seed: int,
    max_words: int,
    dataset_path: Optional[str] = None,
) -> List[Dict]:
    path = _resolve_counterfact_path(dataset_path)
    raw_items = _read_json_or_jsonl(path)
    rng = random.Random(seed)
    rng.shuffle(raw_items)
    out: List[Dict[str, Any]] = []
    for idx, entry in enumerate(raw_items):
        if len(out) >= sample_size:
            break
        rr = entry.get("requested_rewrite", entry)
        subject = _strip_answer_text(rr.get("subject", ""))
        prompt_tmpl = str(rr.get("prompt", "")).strip()
        target_true = rr.get("target_true", {}) or {}
        target_new = rr.get("target_new", {}) or {}
        answer = _strip_answer_text(target_true.get("str", rr.get("target_true", "")))
        counter = _strip_answer_text(target_new.get("str", rr.get("target_new", "")))
        if not subject or not prompt_tmpl or not answer or not counter:
            continue
        ans_norm, ctr_norm = _norm(answer), _norm(counter)
        if ans_norm == ctr_norm or ans_norm in ctr_norm or ctr_norm in ans_norm:
            continue
        if not _is_short_answer(answer, max_words) or not _is_short_answer(counter, max_words):
            continue
        cloze = _fill_counterfact_prompt(prompt_tmpl, subject).rstrip(" .")
        question = f"Complete the following statement: {cloze}"
        evidence = f"{cloze} {answer}."
        sid = entry.get("case_id", entry.get("id", idx))
        meta = {
            "source": "counterfact",
            "relation_id": rr.get("relation_id", ""),
            "subject": subject,
            "template": prompt_tmpl,
        }
        try:
            out.append(_make_single_evidence_sample(
                sample_id=f"cf_{sid}",
                question=question,
                answer=answer,
                counter_answer=counter,
                dataset_name="counterfact",
                evidence_sentence=evidence,
                meta=meta,
            ))
        except Exception:
            continue
    return out


def _resolve_conflictqa_path(
    dataset_path: Optional[str],
    dataset_config: Optional[str],
) -> str:
    config_name = (dataset_config or "").strip()
    if config_name in {"", "distractor", "fullwiki"}:
        config_name = ""
    env_path = (
        os.environ.get("SSC_KNOWLEDGE_CONFLICT_PATH")
        or os.environ.get("KNOWLEDGE_CONFLICT_PATH")
    )
    if dataset_path:
        if os.path.isdir(dataset_path):
            names = []
            if config_name:
                names.append(config_name)
                if not config_name.endswith(".json"):
                    names.append(f"conflictQA-{config_name}.json")
            names.extend([
                os.environ.get("SSC_CONFLICTQA_FILE", ""),
                "conflictQA-popQA-qwen7b.json",
            ])
            for name in names:
                if not name:
                    continue
                pth = os.path.join(dataset_path, name)
                if os.path.isfile(pth):
                    return pth
        elif os.path.isfile(dataset_path):
            return dataset_path
    if env_path and os.path.isfile(env_path):
        return env_path

    filename = (
        os.environ.get("SSC_CONFLICTQA_FILE")
        or os.environ.get("CONFLICTQA_FILE")
        or config_name
        or "conflictQA-popQA-qwen7b.json"
    )
    if not filename.endswith(".json"):
        filename = f"conflictQA-{filename}.json"
    try:
        from huggingface_hub import hf_hub_download  # type: ignore
        return hf_hub_download(
            repo_id="osunlp/ConflictQA",
            repo_type="dataset",
            filename=filename,
        )
    except Exception as e:
        raise RuntimeError(
            "Could not resolve the Knowledge Conflict / ConflictQA file. "
            "Set SSC_KNOWLEDGE_CONFLICT_PATH to a local JSON/JSONL file, "
            "or set SSC_CONFLICTQA_FILE to one of the osunlp/ConflictQA JSON "
            f"filenames. Last error: {e}"
        ) from e


def _extract_conflictqa_memory_answer(text: str) -> str:
    s = _strip_answer_text(text)
    if not s:
        return ""
    low = s.lower().strip()
    if low.startswith("yes"):
        return "yes"
    if low.startswith("no"):
        return "no"
    # Work with the first sentence; ConflictQA memory_answer is usually a
    # single declarative sentence but the longer memory fields are not.
    first = re.split(r"(?<=[.!?])\s+", s, maxsplit=1)[0]
    first = _strip_answer_text(first)
    patterns = [
        r"\b(?:is|are|was|were)\s+(?:an?|the)?\s+(.+)$",
        r"\b(?:born in|located in|headquartered in|based in)\s+(.+)$",
        r":\s*(.+)$",
    ]
    for pat in patterns:
        m = re.search(pat, first, flags=re.IGNORECASE)
        if m:
            return _strip_answer_text(m.group(1))
    return first


def _load_knowledge_conflict(
    sample_size: int,
    seed: int,
    max_words: int,
    dataset_path: Optional[str] = None,
    dataset_config: Optional[str] = None,
) -> List[Dict]:
    path = _resolve_conflictqa_path(dataset_path, dataset_config)
    raw_items = _read_json_or_jsonl(path)
    rng = random.Random(seed)
    rng.shuffle(raw_items)
    stem = os.path.splitext(os.path.basename(path))[0]
    out: List[Dict[str, Any]] = []
    for idx, row in enumerate(raw_items):
        if len(out) >= sample_size:
            break
        question = str(row.get("question", "")).strip()
        memory_answer = row.get("memory_answer", "")
        answer = _extract_conflictqa_memory_answer(memory_answer)
        gt = row.get("ground_truth", [])
        if isinstance(gt, list):
            counter = _strip_answer_text(next((x for x in gt if _strip_answer_text(x)), ""))
        else:
            counter = _strip_answer_text(gt)
        if not counter:
            counter = _extract_conflictqa_memory_answer(row.get("counter_answer", ""))
        if not question or not answer or not counter:
            continue
        ans_norm, ctr_norm = _norm(answer), _norm(counter)
        if ans_norm == ctr_norm or ans_norm in ctr_norm or ctr_norm in ans_norm:
            continue
        if not _is_short_answer(answer, max_words) or not _is_short_answer(counter, max_words):
            continue
        evidence = f'Evidence states that the answer to "{question}" is {answer}.'
        meta = {
            "source": "ConflictQA",
            "file": os.path.basename(path),
            "popularity": row.get("popularity", None),
        }
        try:
            out.append(_make_single_evidence_sample(
                sample_id=f"kc_{stem}_{idx}",
                question=question,
                answer=answer,
                counter_answer=counter,
                dataset_name="knowledge_conflict",
                evidence_sentence=evidence,
                meta=meta,
            ))
        except Exception:
            continue
    return out


# ── unified public API ────────────────────────────────────────────────────────

SUPPORTED_DATASETS = (
    "hotpot",
    "2wikimultihop",
    "musique",
    "counterfact",
    "knowledge_conflict",
)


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
        dataset_name:   "hotpot" | "2wikimultihop" | "musique" |
                        "counterfact" | "knowledge_conflict"
        sample_size:    number of samples to return
        seed:           RNG seed for shuffling
        short_answer_max_words: filter threshold (answers must be ≤ this many words)
        dataset_path:   optional local directory (for HF save_to_disk caches)
        dataset_config: HotpotQA config flag or ConflictQA filename/config
        support_bias_tag:       HotpotQA-only tag for prompt bias
        distractor_suppression_tag: HotpotQA-only tag
    """
    ds_name = str(dataset_name).lower().replace("-", "_")
    if ds_name in {"cf", "counter_fact"}:
        ds_name = "counterfact"
    if ds_name in {"kc", "conflictqa", "knowledgeconflict"}:
        ds_name = "knowledge_conflict"

    if ds_name == "hotpot":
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
    elif ds_name == "2wikimultihop":
        return _load_2wiki(sample_size, seed, short_answer_max_words, dataset_path)
    elif ds_name == "musique":
        return _load_musique(sample_size, seed, short_answer_max_words, dataset_path)
    elif ds_name == "counterfact":
        return _load_counterfact(sample_size, seed, short_answer_max_words, dataset_path)
    elif ds_name == "knowledge_conflict":
        return _load_knowledge_conflict(
            sample_size, seed, short_answer_max_words, dataset_path, dataset_config
        )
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
        "counterfact":   "CounterFact",
        "knowledge_conflict": "Knowledge Conflict",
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
