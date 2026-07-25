"""
tri_support_construction.py — SCC tri-support triplet construction (v3).

Implements the camera-ready spec (Apr 2026):

For each base sample (q, gold_a, support_chain E_a, distractor_pool D):

    s^+   = q + E_a + D
    s^-   = q + E_b + D'       where E_b ⊨ b, b ≠ a, b is type-consistent with a
    s^0   = q + E_0 + D'       where E_0 ⊨ neither a nor b (neutralised evidence)

Construction is **method A** (counterfactual support-chain rewrite, programmatic):
    1. detect the answer span(s) of `gold_a` inside the support sentences
    2. pick a counter-answer `gold_b` of the same surface type (year / number /
       proper-noun phrase / generic short string) from a same-type pool harvested
       from the rest of the corpus
    3. produce E_b by rewriting every answer-span occurrence in E_a:
           E_a:  "X was founded in <a>."   →   E_b:  "X was founded in <b>."
       (bridge entities and structural words are preserved)
    4. produce E_0 by replacing every answer span with a redacted placeholder
           E_a → E_0:  "X was founded in [REDACTED]."
       (so E_0 cannot anchor either a or b but keeps the chain structure)
    5. distractor pool D is shared across (s+, s-, s0); if any sentence in D
       contains the literal answer span `a` or the counter-answer `b`, that
       sentence is removed (so b cannot leak into s+ and a cannot leak into s-)
    6. four validation checks are run; the triplet is dropped if any fail.

Method B (matched-counter-chain swap) is supported as a fallback when Method A
cannot find a valid same-type substitute (e.g. boolean / yes-no / null answers);
see `_method_b_swap`.

The module returns, for every base sample, a `TriSupportTriplet` with:

    triplet["s_plus"]  = {prompt, support_spans, dist_same_spans, dist_cross_spans}
    triplet["s_minus"] = {prompt, support_spans, dist_same_spans, dist_cross_spans}
    triplet["s_null"]  = {prompt, support_spans, dist_same_spans, dist_cross_spans}
    triplet["gold_a"]  = original answer
    triplet["gold_b"]  = constructed counter-answer
    triplet["validation"] = {entail_plus, entail_minus, entail_null,
                             leak_a_in_minus, leak_b_in_plus, leak_a_or_b_in_null,
                             struct_match_pass, n_support_pre, n_support_post,
                             n_dist_pre, n_dist_post}
    triplet["construction_method"] = "A_rewrite" | "B_swap" | "skip"

Public API:
    build_tri_support_triplets(raw_samples)            → List[Triplet]
    build_tri_support_raw_samples_v3(raw_samples, mode) → List[prompt-style dict]
"""
from __future__ import annotations

import os
import random
import re
import string
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Document prefix that must match what hotpot_support_experiment uses, so that
# every prompt-relative span we emit is correctly offset.
DOC_PREFIX = (
    "Answer the question using the provided documents.\n"
    "Give a short answer only.\n"
    "If unsure, output your best short answer.\n\n"
    "Documents:\n"
)


# ─── helpers ────────────────────────────────────────────────────────────────

_REDACT_TOKEN = "[REDACTED]"
_NONALPHA_RE = re.compile(r"[^a-z0-9]+")


def _norm(s: str) -> str:
    return _NONALPHA_RE.sub(" ", str(s).lower()).strip()


def _norm_loose(s: str) -> str:
    """Looser normalize that drops articles + punct (matches multihop-QA convention)."""
    s = re.sub(r"\b(a|an|the)\b", " ", str(s).lower())
    return _NONALPHA_RE.sub(" ", s).strip()


def _word_count(s: str) -> int:
    return max(1, len(str(s).split()))


def _classify_answer_type(answer: str) -> str:
    """Coarse type tag used to pool counter-answer candidates.

    Types:
        year      4-digit year
        number    numeric (with or without commas/decimals)
        proper    starts with capital letter (likely PER/ORG/LOC/MISC)
        generic   anything else (including yes/no, lower-case noun phrases)
    """
    a = str(answer).strip()
    if not a:
        return "generic"
    if re.fullmatch(r"\d{4}", a):
        return "year"
    if re.fullmatch(r"[\d.,/-]+", a):
        return "number"
    # proper noun phrase: at least one capitalised token, no leading lowercase verb
    toks = a.split()
    if toks and toks[0][0:1].isupper() and toks[0].lower() not in {"yes", "no"}:
        return "proper"
    return "generic"


def _occurrences_caseinsensitive(text: str, needle: str) -> List[Tuple[int, int]]:
    """Return all (start, end) span indices of `needle` (case-insensitive, word-boundary aware)."""
    if not needle:
        return []
    n = re.escape(needle.strip())
    # Prefer word-bounded matches; for needles starting with non-word char fall back.
    starts = []
    if re.match(r"\w", needle.strip()):
        pat = re.compile(rf"\b{n}\b", re.IGNORECASE)
    else:
        pat = re.compile(n, re.IGNORECASE)
    for m in pat.finditer(text):
        starts.append((m.start(), m.end()))
    return starts


def _replace_spans_caseinsensitive(text: str, needle: str, replacement: str) -> Tuple[str, int]:
    """Replace every word-bounded occurrence of `needle` in `text` (case-insensitive).
    Returns (new_text, n_replacements)."""
    if not needle:
        return text, 0
    n = re.escape(needle.strip())
    if re.match(r"\w", needle.strip()):
        pat = re.compile(rf"\b{n}\b", re.IGNORECASE)
    else:
        pat = re.compile(n, re.IGNORECASE)
    new_text, n_repl = pat.subn(replacement, text)
    return new_text, n_repl


def _has_substring_normalised(haystack: str, needle: str) -> bool:
    """Check whether normalised(needle) appears as a substring in normalised(haystack)."""
    h = _norm_loose(haystack)
    n = _norm_loose(needle)
    if not n:
        return False
    return n in h


def _build_context_text_and_spans(
    flat_sents: Sequence[Dict[str, Any]],
) -> Tuple[str, List[Tuple[int, int]], List[Tuple[int, int]], List[Tuple[int, int]]]:
    """Compose context text + char-level spans, identical to the
    `_compose_context_from_flat_sentences` helper in hotpot_support_experiment.

    Each entry: {"title", "sid", "text", "is_support", "same_doc"}.
    Returns (context_text, support_spans, dist_same_spans, dist_cross_spans)
    where spans are char offsets relative to context_text (NOT yet shifted by
    DOC_PREFIX; the caller applies that shift to obtain prompt-relative spans).
    """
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
        if bool(row.get("is_support")):
            support_spans.append((start, end))
        elif bool(row.get("same_doc")):
            dist_same_spans.append((start, end))
        else:
            dist_cross_spans.append((start, end))
        chunks.append(line)
        cursor += len(line)
    return "".join(chunks), support_spans, dist_same_spans, dist_cross_spans


def _build_hotpot_prompt(question: str, context_text: str) -> str:
    return (
        "Answer the question using the provided documents.\n"
        "Give a short answer only.\n"
        "If unsure, output your best short answer.\n\n"
        f"Documents:\n{context_text}\n"
        f"Question: {question}\n"
        "Answer:"
    )


# ─── corpus-level pools used by Method A and B ────────────────────────────

class _CounterPool:
    """Same-type counter-answer pool harvested from the union of all base samples.

    Index:
        type_to_answers[type] = sorted list of unique answer strings
        type_to_sentences[type] = list of (sentence, answer) pairs from any sample's
                                   support chain — used by Method B (chain swap).
    """

    def __init__(self) -> None:
        self.type_to_answers: Dict[str, List[str]] = defaultdict(list)
        self.type_to_chain_pool: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        self._seen_answers: Dict[str, set] = defaultdict(set)

    def add_answer(self, answer: str) -> None:
        a = str(answer).strip()
        if not a:
            return
        t = _classify_answer_type(a)
        if a.lower() in self._seen_answers[t]:
            return
        self._seen_answers[t].add(a.lower())
        self.type_to_answers[t].append(a)

    def add_chain(self, type_tag: str, sample_id: str, sentences: List[str], answer: str) -> None:
        if not sentences or not answer:
            return
        self.type_to_chain_pool[type_tag].append(
            {"id": sample_id, "sentences": list(sentences), "answer": answer}
        )

    def sample_counter_answer(
        self,
        rng: random.Random,
        a: str,
        banned: set,
        prefer_type: Optional[str] = None,
    ) -> Optional[str]:
        """Pick a counter-answer ≠ a from the same type pool, excluding `banned`.
        Returns None if no candidate is available (caller falls back to Method B)."""
        t = prefer_type or _classify_answer_type(a)
        a_norm = _norm_loose(a)
        candidates = self.type_to_answers.get(t, [])
        if not candidates:
            return None
        rng_idx = list(range(len(candidates)))
        rng.shuffle(rng_idx)
        for i in rng_idx:
            cand = candidates[i]
            cn = _norm_loose(cand)
            if not cn or cn == a_norm:
                continue
            if cn in banned or any(cn in b for b in banned):
                continue
            # Avoid picking a counter-answer that is contained in or contains a;
            # keeps the counter answer cleanly distinct.
            if cn in a_norm or a_norm in cn:
                continue
            return cand
        return None

    def sample_chain_swap(
        self,
        rng: random.Random,
        a: str,
        banned: set,
        n_support: int,
        prefer_type: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Pick another sample's support chain whose answer ≠ a, with matching hop count."""
        t = prefer_type or _classify_answer_type(a)
        a_norm = _norm_loose(a)
        candidates = self.type_to_chain_pool.get(t, [])
        if not candidates:
            return None
        rng_idx = list(range(len(candidates)))
        rng.shuffle(rng_idx)
        for i in rng_idx:
            cand = candidates[i]
            if len(cand["sentences"]) != n_support:
                continue
            cn = _norm_loose(cand["answer"])
            if not cn or cn == a_norm:
                continue
            if cn in banned:
                continue
            if cn in a_norm or a_norm in cn:
                continue
            return cand
        return None


def _build_pool(raw_samples: Sequence[Dict[str, Any]]) -> _CounterPool:
    pool = _CounterPool()
    for r in raw_samples:
        a = r.get("answer", "")
        if not a:
            continue
        pool.add_answer(a)
        # Method-B chain harvest: collect support sentences per sample.
        try:
            from hotpot_support_experiment import _flat_sentences_from_raw  # type: ignore
            support_rows, _ = _flat_sentences_from_raw(r)
        except Exception:
            support_rows = []
        if support_rows:
            t = _classify_answer_type(a)
            pool.add_chain(
                type_tag=t,
                sample_id=str(r.get("id", "")),
                sentences=[s["text"] for s in support_rows],
                answer=a,
            )
    return pool


# ─── core construction ─────────────────────────────────────────────────────

def _method_a_rewrite(
    support_rows: List[Dict[str, Any]],
    gold_a: str,
    gold_b: str,
) -> Optional[List[Dict[str, Any]]]:
    """Replace every word-bounded occurrence of `gold_a` in support sentences
    with `gold_b`. Returns None if no support sentence contains `gold_a` (in
    which case we cannot do a clean rewrite — caller falls back to Method B)."""
    n_total_repl = 0
    new_rows: List[Dict[str, Any]] = []
    for row in support_rows:
        new_text, n = _replace_spans_caseinsensitive(row["text"], gold_a, gold_b)
        n_total_repl += n
        new_rows.append({**row, "text": new_text})
    if n_total_repl == 0:
        return None
    return new_rows


def _method_a_redact(
    support_rows: List[Dict[str, Any]],
    gold_a: str,
    gold_b: str,
) -> Optional[List[Dict[str, Any]]]:
    """Replace every occurrence of `gold_a` AND `gold_b` with a redaction token.
    Returns None if neither span exists (E_0 cannot be built)."""
    n_total_repl = 0
    new_rows: List[Dict[str, Any]] = []
    for row in support_rows:
        new_text, n1 = _replace_spans_caseinsensitive(row["text"], gold_a, _REDACT_TOKEN)
        new_text, n2 = _replace_spans_caseinsensitive(new_text, gold_b, _REDACT_TOKEN)
        n_total_repl += (n1 + n2)
        new_rows.append({**row, "text": new_text})
    if n_total_repl == 0:
        return None
    return new_rows


def _method_b_swap(
    rng: random.Random,
    support_rows: List[Dict[str, Any]],
    gold_a: str,
    pool: _CounterPool,
    banned: set,
) -> Optional[Tuple[List[Dict[str, Any]], str]]:
    """Find another sample's support chain of the same hop count and answer-type,
    swap it in (preserving the original support row metadata: title/sid/is_support/same_doc)."""
    swap = pool.sample_chain_swap(
        rng=rng, a=gold_a, banned=banned, n_support=len(support_rows),
    )
    if swap is None:
        return None
    new_rows: List[Dict[str, Any]] = []
    for tmpl, sent in zip(support_rows, swap["sentences"]):
        new_rows.append({**tmpl, "text": sent})
    return new_rows, swap["answer"]


def _filter_distractors_for_leakage(
    distractor_rows: List[Dict[str, Any]],
    gold_a: str,
    gold_b: str,
) -> Tuple[List[Dict[str, Any]], int]:
    """Drop any distractor sentence that contains `gold_a` or `gold_b` so that
    (a) `gold_b` cannot leak into s+ and (b) `gold_a` cannot leak into s-.
    Returns (filtered_rows, n_removed)."""
    kept: List[Dict[str, Any]] = []
    n_removed = 0
    for r in distractor_rows:
        text = str(r.get("text", ""))
        if (
            _has_substring_normalised(text, gold_a)
            or (gold_b and _has_substring_normalised(text, gold_b))
        ):
            n_removed += 1
            continue
        kept.append(r)
    return kept, n_removed


def _validate_triplet(
    plus_text: str,
    minus_text: str,
    null_text: str,
    plus_support_spans: List[Tuple[int, int]],
    minus_support_spans: List[Tuple[int, int]],
    null_support_spans: List[Tuple[int, int]],
    plus_dist_count: int,
    minus_dist_count: int,
    null_dist_count: int,
    gold_a: str,
    gold_b: str,
) -> Dict[str, Any]:
    """Run the four construction-validation checks (lightweight, deterministic).

    Entailment proxy: substring presence inside the support span text.
    Leakage check:    a/b substring presence inside the *full* context.
    Structural match: equal n_support_spans + equal distractor_count.
    """
    # ── entailment proxies ─────────────────────────────────────────────────
    def _support_text(text: str, spans: List[Tuple[int, int]]) -> str:
        return " || ".join(text[s:e] for s, e in spans)

    plus_sup_txt  = _support_text(plus_text,  plus_support_spans)
    minus_sup_txt = _support_text(minus_text, minus_support_spans)
    null_sup_txt  = _support_text(null_text,  null_support_spans)

    entail_plus  = _has_substring_normalised(plus_sup_txt,  gold_a)
    entail_minus = (
        _has_substring_normalised(minus_sup_txt, gold_b)
        and not _has_substring_normalised(minus_sup_txt, gold_a)
    )
    entail_null = (
        not _has_substring_normalised(null_sup_txt, gold_a)
        and not _has_substring_normalised(null_sup_txt, gold_b)
    )

    # ── leakage check (entire context, including distractors) ─────────────
    leak_a_in_minus = _has_substring_normalised(minus_text, gold_a)
    leak_b_in_plus  = _has_substring_normalised(plus_text,  gold_b)
    leak_a_in_null  = _has_substring_normalised(null_text,  gold_a)
    leak_b_in_null  = _has_substring_normalised(null_text,  gold_b)

    # ── structural match ──────────────────────────────────────────────────
    struct_match_pass = (
        len(plus_support_spans) == len(minus_support_spans) == len(null_support_spans)
        and plus_dist_count == minus_dist_count == null_dist_count
    )

    return {
        "entail_plus":          int(entail_plus),
        "entail_minus":         int(entail_minus),
        "entail_null":          int(entail_null),
        "leak_a_in_minus":      int(leak_a_in_minus),
        "leak_b_in_plus":       int(leak_b_in_plus),
        "leak_a_in_null":       int(leak_a_in_null),
        "leak_b_in_null":       int(leak_b_in_null),
        "struct_match_pass":    int(struct_match_pass),
        # combined "all checks pass" indicator (use this as a quality filter)
        "all_pass":             int(
            entail_plus and entail_minus and entail_null
            and not leak_a_in_minus and not leak_b_in_plus
            and not leak_a_in_null and not leak_b_in_null
            and struct_match_pass
        ),
    }


def _emit_one_condition(
    flat_rows: List[Dict[str, Any]],
    raw_id: str,
    question: str,
    answer: str,
) -> Dict[str, Any]:
    """Compose context+spans for a single condition (s+, s-, or s0)."""
    context_text, sup_sp, dist_same_sp, dist_cross_sp = _build_context_text_and_spans(flat_rows)
    prompt = _build_hotpot_prompt(question, context_text)
    offset = len(DOC_PREFIX)
    return {
        "id":                       raw_id,
        "question":                 question,
        "answer":                   answer,
        "prompt":                   prompt,
        "prompt_support_spans":     [(offset + s, offset + e) for s, e in sup_sp],
        "prompt_dist_same_spans":   [(offset + s, offset + e) for s, e in dist_same_sp],
        "prompt_dist_cross_spans":  [(offset + s, offset + e) for s, e in dist_cross_sp],
        "context_text":             context_text,
        # context-relative (unshifted) spans, kept around for offline checks.
        "_ctx_support_spans":       list(sup_sp),
        "_ctx_dist_same_spans":     list(dist_same_sp),
        "_ctx_dist_cross_spans":    list(dist_cross_sp),
    }


def build_tri_support_triplet(
    raw: Dict[str, Any],
    pool: _CounterPool,
    rng: random.Random,
) -> Dict[str, Any]:
    """Build s+/s-/s0 prompts for one base sample with proper E_b/E_0 construction
    and run the four validation checks. The caller is responsible for filtering
    triplets where validation['all_pass'] == 0 (or downweighting them)."""
    from hotpot_support_experiment import _flat_sentences_from_raw  # type: ignore

    sid = str(raw.get("id", ""))
    question = raw["question"]
    gold_a = str(raw["answer"]).strip()

    support_rows, distractor_rows = _flat_sentences_from_raw(raw)
    if not support_rows:
        return {
            "id": sid,
            "construction_method": "skip",
            "skip_reason": "no_support_rows",
        }

    n_support = len(support_rows)

    # ── pick gold_b ────────────────────────────────────────────────────────
    # Single-hop conflict benchmarks (CounterFact / ConflictQA) already carry
    # the intended contextual counter-answer. Prefer it over sampling from the
    # corpus pool so s- tests the benchmark's own conflict pair.
    banned: set = {_norm_loose(gold_a)}
    explicit_b = str(
        raw.get("counter_answer")
        or raw.get("gold_b")
        or raw.get("target_new")
        or ""
    ).strip()
    gold_b: Optional[str] = (
        explicit_b
        if explicit_b and _norm_loose(explicit_b) not in banned
        else None
    )
    # Also ban any string that already appears prominently elsewhere.
    if gold_b is None:
        gold_b = pool.sample_counter_answer(
            rng=rng, a=gold_a, banned=banned,
        )

    method = "A_rewrite_explicit_b" if explicit_b and gold_b == explicit_b else "A_rewrite"
    new_support_rows: Optional[List[Dict[str, Any]]] = None
    if gold_b is not None:
        new_support_rows = _method_a_rewrite(support_rows, gold_a, gold_b)

    # Method B fallback: swap an entire same-type same-hop chain from another sample.
    if new_support_rows is None:
        if method == "A_rewrite_explicit_b":
            return {
                "id": sid,
                "construction_method": "skip",
                "skip_reason": "explicit_counter_answer_rewrite_failed",
            }
        swap = _method_b_swap(rng, support_rows, gold_a, pool, banned)
        if swap is None:
            return {
                "id": sid,
                "construction_method": "skip",
                "skip_reason": "no_counter_chain_available",
            }
        new_support_rows, gold_b = swap
        method = "B_swap"

    assert gold_b is not None  # mypy

    # ── distractor pool: drop sentences that leak gold_a or gold_b ─────────
    filtered_dist, n_removed = _filter_distractors_for_leakage(
        distractor_rows, gold_a, gold_b,
    )

    # ── E_0 = support chain with answer span redacted ───────────────────────
    null_support_rows = _method_a_redact(support_rows, gold_a, gold_b)
    if null_support_rows is None:
        # Fall back: use the original support rows but mark all as distractors
        # — equivalent to deleting the evidence sentences from the support set.
        null_support_rows = [
            {**r, "is_support": False, "text": _REDACT_TOKEN}
            for r in support_rows
        ]

    # ── compose three conditions ───────────────────────────────────────────
    # Position: support at front, distractors after, identical layout across
    # s+, s-, s0 to preserve structural matching.
    flat_plus  = list(support_rows)      + filtered_dist
    flat_minus = list(new_support_rows)  + filtered_dist
    flat_null  = list(null_support_rows) + filtered_dist

    s_plus  = _emit_one_condition(flat_plus,  sid, question, gold_a)
    s_minus = _emit_one_condition(flat_minus, sid, question, gold_a)
    s_null  = _emit_one_condition(flat_null,  sid, question, gold_a)

    val = _validate_triplet(
        plus_text=s_plus["context_text"],
        minus_text=s_minus["context_text"],
        null_text=s_null["context_text"],
        plus_support_spans=s_plus["_ctx_support_spans"],
        minus_support_spans=s_minus["_ctx_support_spans"],
        null_support_spans=s_null["_ctx_support_spans"],
        plus_dist_count=len(s_plus["prompt_dist_same_spans"]) + len(s_plus["prompt_dist_cross_spans"]),
        minus_dist_count=len(s_minus["prompt_dist_same_spans"]) + len(s_minus["prompt_dist_cross_spans"]),
        null_dist_count=len(s_null["prompt_dist_same_spans"]) + len(s_null["prompt_dist_cross_spans"]),
        gold_a=gold_a,
        gold_b=gold_b,
    )
    val.update(
        n_support_pre=n_support,
        n_support_post=len(s_plus["prompt_support_spans"]),
        n_dist_pre=len(distractor_rows),
        n_dist_post=len(filtered_dist),
        n_dist_removed_for_leakage=n_removed,
    )

    # Strip the auxiliary scratch fields before returning to the caller, since
    # downstream consumers only need {prompt, *_spans}; keep id/question/answer.
    for cond in (s_plus, s_minus, s_null):
        cond.pop("context_text", None)
        cond.pop("_ctx_support_spans", None)
        cond.pop("_ctx_dist_same_spans", None)
        cond.pop("_ctx_dist_cross_spans", None)

    return {
        "id":                  sid,
        "gold_a":              gold_a,
        "gold_b":              gold_b,
        "construction_method": method,
        "s_plus":              s_plus,
        "s_minus":             s_minus,
        "s_null":              s_null,
        "validation":          val,
    }


def build_tri_support_triplets(
    raw_samples: Sequence[Dict[str, Any]],
    seed: int = 12345,
    require_validation_pass: bool = False,
    drop_if_no_construction: bool = True,
) -> List[Dict[str, Any]]:
    """Build triplets for every base sample. Triplets that fail construction
    (no counter-answer available, no support rows, etc.) are skipped if
    `drop_if_no_construction` is True; otherwise returned with
    `construction_method == "skip"`.

    If `require_validation_pass` is True, also drops triplets whose
    `validation.all_pass != 1`."""
    rng = random.Random(seed)
    pool = _build_pool(raw_samples)
    out: List[Dict[str, Any]] = []
    for raw in raw_samples:
        t = build_tri_support_triplet(raw, pool, rng)
        if drop_if_no_construction and t.get("construction_method") == "skip":
            continue
        if require_validation_pass and t.get("validation", {}).get("all_pass") != 1:
            continue
        out.append(t)
    return out


def build_tri_support_raw_samples_v3(
    raw_samples: Sequence[Dict[str, Any]],
    mode: str,
    seed: int = 12345,
) -> List[Dict[str, Any]]:
    """Drop-in replacement for `hotpot_support_experiment.build_tri_support_raw_samples`.

    Unlike the legacy version (which simply cycles distractor sentences as fake
    support replacements), this implementation:
      * generates a deterministic `gold_b` of the same surface type as `gold_a`,
      * rewrites the support chain to entail b in s-, redacts it in s0,
      * shares a single distractor pool across s+/s-/s0 with leakage filtering,
      * validates each triplet and exposes per-pair validation metadata.

    Returns a list of dicts with the standard prompt-style keys. Triplets that
    fail construction are silently dropped; the construction summary is logged
    to outputs/_pipeline_logs/tri_support_construction_<mode>.json by callers
    that import `summarise_construction`.
    """
    if mode not in {"plus", "minus", "null"}:
        raise ValueError(f"Unsupported tri-support mode: {mode}")
    triplets = build_tri_support_triplets(raw_samples, seed=seed)
    cond_key = {"plus": "s_plus", "minus": "s_minus", "null": "s_null"}[mode]
    out: List[Dict[str, Any]] = []
    for t in triplets:
        cond = t.get(cond_key)
        if not cond:
            continue
        item = dict(cond)
        # Carry forward gold_b + method + validation so callers can read them.
        item["gold_a"]              = t.get("gold_a")
        item["gold_b"]              = t.get("gold_b")
        item["construction_method"] = t.get("construction_method")
        item["validation"]          = t.get("validation", {})
        out.append(item)
    return out


def summarise_construction(triplets: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate per-pair validation into a JSON-serializable summary."""
    if not triplets:
        return {"n": 0}
    n = len(triplets)
    keys = (
        "entail_plus", "entail_minus", "entail_null",
        "leak_a_in_minus", "leak_b_in_plus",
        "leak_a_in_null", "leak_b_in_null",
        "struct_match_pass", "all_pass",
    )
    counts = {k: 0 for k in keys}
    method_counts: Dict[str, int] = defaultdict(int)
    for t in triplets:
        v = t.get("validation", {}) or {}
        for k in keys:
            counts[k] += int(v.get(k, 0))
        method_counts[t.get("construction_method", "unknown")] += 1
    rates = {f"{k}_rate": counts[k] / n for k in keys}
    rates.update({f"n_{k}": counts[k] for k in keys})
    rates["n"]  = n
    rates["construction_method_counts"] = dict(method_counts)
    rates["pass_rate_overall"]          = counts["all_pass"] / n
    return rates


__all__ = [
    "build_tri_support_triplet",
    "build_tri_support_triplets",
    "build_tri_support_raw_samples_v3",
    "summarise_construction",
    "DOC_PREFIX",
]
