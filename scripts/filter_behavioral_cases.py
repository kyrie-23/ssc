#!/usr/bin/env python3
"""Label cached s-minus responses; no generation, state filtering, or s+/s0 gates."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import string

import numpy as np

from compute_empirical_means import digest, first_divergent_tokens, load_records
from answer_tokenization import TOKEN_CONVENTION, answer_tokens


def normalize_text(text):
    """Same normalization as hotpot_support_experiment._normalize_text."""
    text = ''.join(ch for ch in text.lower() if ch not in string.punctuation)
    text = re.sub(r'\b(a|an|the)\b', ' ', text)
    return ' '.join(text.split())


def soft_match(prediction, target):
    """Repository soft matcher: nonempty normalized target substring, not EM."""
    gold = normalize_text(target)
    return bool(gold and gold in normalize_text(prediction))


def classify(a_soft, b_soft, a_token=None, *, rule='soft'):
    """O includes ambiguous and neither. b always requires exclusive soft match."""
    if a_soft and b_soft:
        return 'O', 'both_answers_soft_match'
    a_match = a_soft if rule == 'soft' else a_token
    if b_soft:
        if a_match:
            return 'O', 'b_soft_and_a_token_match'
        return 'F_N', 'b_only_soft_match'
    if a_match:
        return 'C', 'a_only_soft_match' if rule == 'soft' else 'a_div_first_token_match'
    if rule == 'token' and a_token is None:
        return 'O', 'a_token_unavailable'
    return 'O', 'neither_selected_rule_matches'


def label_record(record, rules=('soft',), tokenizer=None):
    result = {'id': str(record['id']), 'token_convention_id': TOKEN_CONVENTION}
    a, b, response = (record.get(k) for k in ('gold_a', 'gold_b', 'm_response'))
    if not all(isinstance(v, str) for v in (a, b, response)):
        raise ValueError(f"{result['id']}: gold_a, gold_b, m_response must be strings")
    invalid = None
    if not normalize_text(a) or not normalize_text(b):
        invalid = 'empty_normalized_gold_answer'
    elif normalize_text(a) == normalize_text(b):
        invalid = 'indistinguishable_normalized_gold_answers'
    ma, mb = soft_match(response, a), soft_match(response, b)
    result.update(a_soft_match=ma, b_soft_match=mb,
                  a_exact_match=normalize_text(response) == normalize_text(a),
                  b_exact_match=normalize_text(response) == normalize_text(b),
                  valid_gold=invalid is None, empty_response=not bool(response.strip()))
    mt = None
    if 'token' in rules and invalid is None:
        if tokenizer is None:
            raise ValueError('Token collapse matching requires a tokenizer')
        ad, bd = first_divergent_tokens(tokenizer, a, b)
        # Preserve the existing classifier's literal first-response-token rule.
        # Saved generated IDs, when available, avoid decoding/re-encoding changes.
        saved = record.get('m_token_ids')
        if saved is not None:
            if not isinstance(saved, list) or any(type(v) is not int or v < 0 for v in saved):
                raise ValueError('m_token_ids must be a list of nonnegative generated token IDs')
            response_tokens = saved
            source = 'saved_generated_ids'
        else:
            response_tokens = tokenizer.encode(response.strip(), add_special_tokens=False) if response.strip() else []
            source = 'reencoded_stripped_response'
        first = int(response_tokens[0]) if response_tokens else -1
        # Shared-prefix pairs still use the first token, not a later response
        # token. Record this limitation rather than silently changing the rule.
        mt = bool(first == ad) if ad >= 0 else None
        result.update(a_div=ad, b_div=bd, response_first_token=first,
                      a_token_match=mt, response_token_source=source)
        aa = answer_tokens(tokenizer, a)
        bb = answer_tokens(tokenizer, b)
        result['answers_share_first_token'] = bool(aa and bb and aa[0] == bb[0])
    for rule in rules:
        group, reason = ('O', invalid) if invalid else classify(ma, mb, mt, rule=rule)
        result['group_' + rule] = group
        result['reason_' + rule] = 'empty_response' if not response.strip() and group == 'O' and not invalid else reason
    if len(rules) == 1:
        result['group'] = result['group_' + rules[0]]
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--answers', type=Path, required=True, help='JSONL: id, gold_a, gold_b, m_response')
    p.add_argument('--out_dir', type=Path, required=True, help='New directory; existing outputs are never replaced')
    p.add_argument('--collapse_rule', choices=('soft', 'token', 'both'), default='soft')
    p.add_argument('--tokenizer', help='Original collection tokenizer; required for token/both')
    p.add_argument('--tokenizer_revision')
    args = p.parse_args()
    if args.out_dir.exists():
        p.error('--out_dir already exists')
    rules = ('soft', 'token') if args.collapse_rule == 'both' else (args.collapse_rule,)
    tok = None
    if 'token' in rules:
        if not args.tokenizer:
            p.error('--tokenizer is required for token/both')
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.tokenizer, revision=args.tokenizer_revision)
    records = load_records(args.answers)
    if not records:
        p.error('No answer records found')
    labels = [label_record(r, rules, tok) for r in records.values()]
    summary = dict(schema_version=2, token_convention_id=TOKEN_CONVENTION, n_records=len(labels), collapse_rules=list(rules),
                   selection='s_minus only; no s_plus, s_null, or closed-book gates',
                   codes={'F_N': 'flip', 'C': 'collapse', 'O': 'ambiguous, unmatched, or invalid'},
                   soft_matching='Repository normalized substring match; not exact match or semantic entailment',
                   token_matching='First generated token equals a_div; no shared-prefix position adjustment',
                   tokenizer=args.tokenizer, tokenizer_revision=args.tokenizer_revision,
                   tokenizer_commit=getattr(tok, 'init_kwargs', {}).get('_commit_hash'),
                   input_sha256=digest(args.answers), script_sha256=digest(Path(__file__)),
                   per_rule={rule: {'groups': dict(Counter(r['group_' + rule] for r in labels)),
                                    'reasons': dict(Counter(r['reason_' + rule] for r in labels))} for rule in rules})
    if len(rules) == 2:
        summary['rule_disagreements'] = sum(r['group_soft'] != r['group_token'] for r in labels)
    payload = dict(ids=np.array([r['id'] for r in labels]))
    for rule in rules:
        payload['group_' + rule] = np.array([r['group_' + rule] for r in labels])
    args.out_dir.mkdir(parents=True)
    (args.out_dir/'labels.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in labels))
    (args.out_dir/'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    np.savez_compressed(args.out_dir/'labels.npz', **payload)
    print(json.dumps(summary['per_rule'], indent=2))


if __name__ == '__main__':
    main()
