#!/usr/bin/env python3
"""Build layerwise empirical answer prototypes from cached prompt states.

No model forwards or behavioral filtering. a/b are separate gold-label pools,
both drawn from the explicitly selected context. See README for interpretation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import unicodedata

import numpy as np


def canonical_answer(text):
    """Normalize Unicode/whitespace only; preserve case and punctuation."""
    if not isinstance(text, str):
        raise ValueError("Gold answers must be strings")
    return " ".join(unicodedata.normalize("NFC", text).split())


def first_divergent_tokens(tokenizer, a, b):
    """Repository convention: leading space, no special tokens; no EOS fallback."""
    aa = tokenizer.encode(" " + a.strip(), add_special_tokens=False) or tokenizer.encode(a.strip(), add_special_tokens=False)
    bb = tokenizer.encode(" " + b.strip(), add_special_tokens=False) or tokenizer.encode(b.strip(), add_special_tokens=False)
    pos = 0
    while pos < min(len(aa), len(bb)) and aa[pos] == bb[pos]:
        pos += 1
    if pos == len(aa) or pos == len(bb):
        return -1, -1
    return int(aa[pos]), int(bb[pos])


def load_records(path):
    records = {}
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        record = json.loads(line)
        sid = str(record["id"])
        if sid in records:
            raise ValueError(f"Duplicate response ID {sid!r} at line {number}")
        records[sid] = record
    return records


def validate_ids(ids):
    ids = np.asarray(ids)
    if ids.ndim != 1:
        raise ValueError("Cache IDs must be one-dimensional")
    ids = ids.astype(str)
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate cache IDs")
    return ids


def build_pool(states, ids, labels, min_count):
    """None labels are excluded; all observed classes remain in the artifact."""
    if states.ndim != 3 or states.shape[0] != len(ids) or len(labels) != len(ids):
        raise ValueError("Expected states [example, layer, hidden] aligned with IDs/labels")
    if min_count < 1:
        raise ValueError("min_count must be positive")
    classes = sorted({label for label in labels if label is not None})
    lookup = {label: i for i, label in enumerate(classes)}
    membership = np.array([lookup.get(label, -1) for label in labels], dtype=np.int64)
    sums = np.zeros((len(classes), *states.shape[1:]), dtype=np.float64)
    counts = np.zeros(len(classes), dtype=np.int64)
    global_sum = np.zeros(states.shape[1:], dtype=np.float64)
    for i, cls in enumerate(membership):
        if cls >= 0:
            if not np.isfinite(states[i]).all():
                raise ValueError("Nonfinite state passed to build_pool")
            sums[cls] += states[i]
            counts[cls] += 1
            global_sum += states[i]
    means = sums / counts[:, None, None] if len(classes) else sums.copy()
    return dict(class_labels=np.array(classes, dtype=str), counts=counts,
                sums=sums, means=means, eligible=counts >= min_count,
                ids=np.array(ids, dtype=str), class_index=membership,
                global_sum=global_sum, n_reference=np.array(counts.sum()),
                min_per_class=np.array(min_count))


def get_mean(pool, label, *, exclude_id=None, exclude_state=None):
    """Return (mean or None, remaining count), applying threshold after LOO.

    For a reference-pool query, supply its ID and its ORIGINAL cached state.
    Never subtract an intervened state. Independent queries need no exclusion.
    """
    found = np.flatnonzero(pool["class_labels"] == str(label))
    if not len(found):
        return None, 0
    cls = int(found[0])
    count = int(pool["counts"][cls])
    total = pool["sums"][cls].copy()
    if exclude_id is not None:
        rows = np.flatnonzero(pool["ids"] == str(exclude_id))
        if len(rows) and pool["class_index"][rows[0]] == cls:
            if exclude_state is None:
                raise ValueError("Excluding a member requires its original cached state")
            state = np.asarray(exclude_state)
            if state.shape != total.shape or not np.isfinite(state).all():
                raise ValueError("Invalid exclusion state")
            total -= state
            count -= 1
    if count < int(pool["min_per_class"]):
        return None, count
    return total / count, count


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--states", type=Path, required=True, help="NPZ with ids and H_<state>")
    parser.add_argument("--answers", type=Path, required=True, help="JSONL with id, gold_a, gold_b")
    parser.add_argument("--state", choices=("s_minus", "s_plus", "s_null"), required=True)
    parser.add_argument("--out_dir", type=Path, required=True, help="New directory; never overwrites a run")
    parser.add_argument("--definition", choices=("both", "answer", "token"), default="both")
    parser.add_argument("--tokenizer", help="Exact tokenizer name/path used for collection; no model loaded")
    parser.add_argument("--tokenizer_revision", help="Pinned tokenizer revision, if applicable")
    parser.add_argument("--min_per_class", type=int, default=5)
    args = parser.parse_args()
    if args.min_per_class < 1:
        parser.error("--min_per_class must be positive")
    if args.out_dir.exists():
        parser.error("--out_dir already exists; choose a new directory")
    records = load_records(args.answers)
    with np.load(args.states, allow_pickle=False) as cache:
        ids = validate_ids(cache["ids"])
        h = cache["H_" + args.state]
        if h.ndim != 3 or h.shape[0] != len(ids) or not all(h.shape):
            raise ValueError("Invalid hidden-state shape; expected nonempty [N, L, d]")
        if not np.issubdtype(h.dtype, np.floating):
            raise ValueError("Hidden states must have floating dtype")
        ok = cache["ok_" + args.state] if "ok_" + args.state in cache else np.ones(len(ids), bool)
        if ok.shape != (len(ids),) or ok.dtype != np.bool_:
            raise ValueError("Capture-success mask must be a boolean vector aligned with IDs")
        saved_tokens = None
        if "Y" in cache and "token_ids" in cache:
            saved_tokens = cache["token_ids"][cache["Y"]]
            if saved_tokens.shape != (len(ids),):
                raise ValueError("Saved token labels are not aligned with cache IDs")
    needs_tokens = args.definition in ("both", "token")
    tokenizer = None
    if needs_tokens:
        if not args.tokenizer:
            parser.error("Token means require --tokenizer matching the original collection")
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, revision=args.tokenizer_revision)
    definitions = ("answer", "token") if args.definition == "both" else (args.definition,)
    labels = {definition: {side: [None] * len(ids) for side in ("a", "b")} for definition in definitions}
    exclusions = []
    for i, sid in enumerate(ids):
        reason = None
        rec = records.get(sid)
        if not ok[i]:
            reason = "capture_failed"
        elif not np.isfinite(h[i]).all():
            reason = "nonfinite_state"
        elif rec is None:
            reason = "missing_answer_record"
        if reason:
            exclusions.append(dict(id=sid, definition="all", reason=reason))
            continue
        a, b = (canonical_answer(rec.get("gold_" + side, "")) for side in ("a", "b"))
        if not a or not b or a == b:
            exclusions.append(dict(id=sid, definition="all", reason="empty_or_identical_answers"))
            continue
        if "answer" in definitions:
            labels["answer"]["a"][i], labels["answer"]["b"][i] = a, b
        if needs_tokens:
            # Preserve original spelling/spacing convention for token identity.
            ta, tb = first_divergent_tokens(tokenizer, rec["gold_a"], rec["gold_b"])
            if saved_tokens is not None and int(saved_tokens[i]) != tb:
                raise ValueError(f"{sid}: b_div disagrees with saved labels; check answers/tokenizer")
            if ta < 0 or tb < 0:
                exclusions.append(dict(id=sid, definition="token", reason="no_divergent_token"))
            else:
                labels["token"]["a"][i], labels["token"]["b"][i] = str(ta), str(tb)
    pools, reports = {}, {}
    for definition in definitions:
        for side in ("a", "b"):
            key = definition + "_" + side
            pool = build_pool(h, ids, labels[definition][side], args.min_per_class)
            pools[key] = pool
            counts = pool["counts"]
            reports[key] = dict(n_reference=int(counts.sum()), n_classes=len(counts),
                                eligible_classes=int(pool["eligible"].sum()),
                                eligible_reference_examples=int(counts[pool["eligible"]].sum()),
                                loo_eligible_classes=int((counts >= args.min_per_class + 1).sum()),
                                class_counts=dict(zip(pool["class_labels"].tolist(), counts.tolist())))
    metadata = dict(schema_version=1, state=args.state, hidden_shape=list(h.shape),
                    min_per_class=args.min_per_class, pools=reports, exclusions=exclusions,
                    reference_convention="Separate gold-a and gold-b pools, same selected context; no response filtering",
                    answer_normalization="NFC + collapsed whitespace; case/punctuation preserved; no alias merging",
                    token_convention="Leading space, no special tokens; strict-prefix pairs excluded only from token means",
                    means="Raw arithmetic layerwise hidden-state means; no normalization or centering",
                    position="Inherited from input cache; expected final prompt token; not verified by this script",
                    layers="Inherited cache indices; final entry may include final model normalization",
                    tokenizer=args.tokenizer, tokenizer_revision=args.tokenizer_revision,
                    tokenizer_commit=getattr(tokenizer, "init_kwargs", {}).get("_commit_hash"),
                    inputs={str(p.resolve()): digest(p) for p in (args.states, args.answers)},
                    script_sha256=digest(Path(__file__)),
                    note="Coverage applies only to supplied cache; previously filtered examples cannot be recovered")
    args.out_dir.mkdir(parents=True)
    for key, pool in pools.items():
        np.savez_compressed(args.out_dir / (key + ".npz"), **pool)
    (args.out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({key: {k: v for k, v in report.items() if k != "class_counts"}
                      for key, report in reports.items()}, indent=2))


if __name__ == "__main__":
    main()
