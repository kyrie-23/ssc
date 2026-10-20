#!/usr/bin/env python3
"""Audit existing records and write explicit analysis cohorts; never alter prompts."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re

import numpy as np

from compute_empirical_means import digest, load_records, validate_ids
from filter_behavioral_cases import label_record, normalize_text, soft_match
from answer_tokenization import TOKEN_CONVENTION


def response_flags(record, labels):
    response = record['m_response']
    normalized = normalize_text(response)
    flags = []
    for side in ('a', 'b'):
        if labels[side+'_soft_match'] and not labels[side+'_exact_match']:
            flags.append(side+'_substring_only')
            target = normalize_text(record['gold_'+side])
            if not re.search(r'(?<!\w)' + re.escape(target) + r'(?!\w)', normalized):
                flags.append(side+'_inside_word_match')
    if '\n' in response.strip():
        flags.append('multiline_response')
        first = response.strip().split('\n')[0].strip()
        if any(soft_match(first, record['gold_'+s]) != labels[s+'_soft_match'] for s in ('a','b')):
            flags.append('legacy_first_line_changes_match')
    if re.search(r'\b(no|not|neither|incorrect|wrong)\b', response.lower()) and (
            labels['a_soft_match'] or labels['b_soft_match']):
        flags.append('possible_negated_answer_mention')
    return flags


def state_index(path, state):
    """Optional cached-state validity, separate from behavioral labeling."""
    if path is None:
        return None
    with np.load(path, allow_pickle=False) as cache:
        ids = validate_ids(cache['ids'])
        h = cache['H_'+state]
        if h.ndim != 3 or h.shape[0] != len(ids) or not all(h.shape):
            raise ValueError('States must have shape [example, layer, hidden]')
        ok = cache['ok_'+state] if 'ok_'+state in cache else np.ones(len(ids), bool)
        if ok.shape != (len(ids),) or ok.dtype != np.bool_:
            raise ValueError('Invalid state capture mask')
        finite = np.isfinite(h).all(axis=(1,2))
    return {sid: ('capture_failed' if not success else 'nonfinite_state' if not fin else 'valid')
            for sid, success, fin in zip(ids, ok, finite)}


def audit_record(record, rules=('soft',), tokenizer=None, *, prompts=None, states=None,
                 require_validation=False, require_splus=False, exclude_review=False):
    """Return annotations without modifying the input. Flags alone do not exclude."""
    sid = str(record['id'])
    technical, filters, flags = [], [], []
    needed = ('gold_a','gold_b','m_response')
    valid_fields = all(isinstance(record.get(k), str) for k in needed)
    if not valid_fields:
        technical.append('missing_or_nonstring_answer_fields')
        labels = {f'group_{r}':'O' for r in rules}
        labels.update({f'reason_{r}':'invalid_record' for r in rules})
    else:
        labels = label_record(record, rules, tokenizer)
        if not labels['valid_gold']:
            technical.append('invalid_gold_answers')
        if labels['empty_response']:
            technical.append('empty_response')
        flags = response_flags(record, labels)
    state_status = 'not_checked' if states is None else states.get(sid, 'missing_state')
    if states is not None and state_status != 'valid':
        technical.append(state_status)
    construction = 'unknown'
    method = None
    if prompts is not None:
        prompt_record = prompts.get(sid)
        if prompt_record is None:
            technical.append('missing_prompt_record')
        else:
            method = prompt_record.get('construction_method')
            if any(prompt_record.get('gold_'+s) != record.get('gold_'+s) for s in ('a','b')):
                technical.append('prompt_answer_identity_mismatch')
            check = prompt_record.get('validation', {}).get('all_pass')
            if check is not None:
                if check not in (0, 1):
                    raise ValueError(f'{sid}: invalid validation.all_pass')
                construction = 'pass' if check else 'fail'
            if construction == 'fail':
                flags.append('construction_validation_failed')
            if method == 'B_swap':
                flags.append('legacy_chain_swap')
    if require_validation and construction != 'pass':
        filters.append('construction_validation_'+construction)
    p_response = record.get('p_response')
    plus = (bool(soft_match(p_response, record['gold_a']))
            if isinstance(p_response, str) and isinstance(record.get('gold_a'), str) else None)
    n_response = record.get('s0_response')
    null_neither = (not soft_match(n_response, record['gold_a']) and not soft_match(n_response, record['gold_b'])
                    if isinstance(n_response, str) and valid_fields else None)
    if require_splus and plus is not True:
        filters.append('splus_not_a' if plus is False else 'splus_unknown')
    if exclude_review and flags:
        filters.append('review_flags_present')
    eligible, reasons, legacy = {}, {}, {}
    for rule in rules:
        group = labels['group_'+rule]
        reasons[rule] = technical + filters + ([] if group in ('C','F_N') else [labels['reason_'+rule]])
        eligible[rule] = not reasons[rule]
        # Historical soft-label gate comparison only, not silently imposed.
        # Legacy ambiguous-answer priority is NOT reproduced; diagnostics retain new labels.
        legacy[rule] = plus is True and (group == 'C' or (group == 'F_N' and null_neither is True))
    return dict(labels=labels, technical_reasons=technical, filter_reasons=filters,
                review_flags=flags, state_status=state_status,
                construction_validation=construction, construction_method=method,
                splus_matches_a=plus, null_matches_neither=null_neither,
                legacy_gate_pass=legacy, eligible=eligible, exclusion_reasons=reasons)


def summarize(rows, rules):
    report = dict(n_input=len(rows), technical_reasons={}, review_flags={}, per_rule={})
    report['technical_reasons'] = dict(Counter(reason for row in rows for reason in row['cleaning']['technical_reasons']))
    report['review_flags'] = dict(Counter(flag for row in rows for flag in row['cleaning']['review_flags']))
    for rule in rules:
        valid = [r for r in rows if not r['cleaning']['technical_reasons']]
        filtered = [r for r in valid if not r['cleaning']['filter_reasons']]
        selected = [r for r in filtered if r['cleaning']['eligible'][rule]]
        report['per_rule'][rule] = dict(
            funnel=dict(input=len(rows), technically_valid=len(valid), after_optional_filters=len(filtered), clean_behavior=len(selected)),
            raw_groups=dict(Counter(r['cleaning']['labels']['group_'+rule] for r in rows)),
            selected_groups=dict(Counter(r['cleaning']['labels']['group_'+rule] for r in selected)),
            first_exclusion_reason=dict(Counter(r['cleaning']['exclusion_reasons'][rule][0] for r in rows
                                                if r['cleaning']['exclusion_reasons'][rule])),
            all_exclusion_reasons=dict(Counter(reason for r in rows for reason in r['cleaning']['exclusion_reasons'][rule])),
            selected_passing_legacy_gates=sum(r['cleaning']['legacy_gate_pass'][rule] for r in selected))
    if len(rules) == 2:
        report['label_disagreements'] = sum(r['cleaning']['labels']['group_soft'] != r['cleaning']['labels']['group_token'] for r in rows)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--answers', type=Path, required=True)
    p.add_argument('--out_dir', type=Path, required=True)
    p.add_argument('--prompts', type=Path, help='Optional frozen original triplets with gold identities/validation')
    p.add_argument('--states', type=Path, help='Optional NPZ for state validity checks')
    p.add_argument('--state', choices=('s_minus','s_plus','s_null'), default='s_minus')
    p.add_argument('--collapse_rule', choices=('soft','token','both'), default='soft')
    p.add_argument('--tokenizer')
    p.add_argument('--tokenizer_revision')
    p.add_argument('--require_validation_pass', action='store_true')
    p.add_argument('--require_splus_a', action='store_true')
    p.add_argument('--exclude_review_flags', action='store_true', help='Explicit stricter sensitivity cohort; not default')
    args = p.parse_args()
    if args.out_dir.exists():
        p.error('Choose a new output directory')
    if args.require_validation_pass and args.prompts is None:
        p.error('--require_validation_pass requires --prompts')
    rules = ('soft','token') if args.collapse_rule == 'both' else (args.collapse_rule,)
    tokenizer = None
    if 'token' in rules:
        if not args.tokenizer:
            p.error('Token matching requires --tokenizer')
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, revision=args.tokenizer_revision)
    records = load_records(args.answers)
    if not records:
        p.error('No answer records')
    prompts = load_records(args.prompts) if args.prompts else None
    states = state_index(args.states, args.state)
    if any('cleaning' in r for r in records.values()):
        p.error('Input already contains a cleaning field; use original answer records')
    rows = [dict(record, cleaning=audit_record(record, rules, tokenizer, prompts=prompts, states=states,
                require_validation=args.require_validation_pass, require_splus=args.require_splus_a,
                exclude_review=args.exclude_review_flags)) for record in records.values()]
    report = summarize(rows, rules)
    report['configuration'] = {k: str(v) if isinstance(v, Path) else v for k,v in vars(args).items()}
    report['schema_version'] = 2
    report['token_convention_id'] = TOKEN_CONVENTION
    report['input_sha256'] = {str(path.resolve()): digest(path) for path in (args.answers,args.prompts,args.states) if path}
    report['script_sha256'] = {path.name: digest(path) for path in (Path(__file__),Path(__file__).with_name('filter_behavioral_cases.py'))}
    report['source_coverage'] = dict(prompt_records=None if prompts is None else len(prompts),
                                     state_records=None if states is None else len(states),
                                     note='Input answer records define the denominator; earlier collection exclusions cannot be recovered')
    args.out_dir.mkdir(parents=True)
    def write_rows(name, selected):
        (args.out_dir/name).write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in selected))
    write_rows('audited.jsonl', rows)
    write_rows('review.jsonl', [r for r in rows if r['cleaning']['review_flags'] or r['cleaning']['technical_reasons'] or
                              any(not r['cleaning']['eligible'][rule] for rule in rules)])
    for rule in rules:
        write_rows('selected_'+rule+'.jsonl', [r for r in rows if r['cleaning']['eligible'][rule]])
    (args.out_dir/'summary.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report['per_rule'], indent=2))


if __name__ == '__main__':
    main()
