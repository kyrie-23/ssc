#!/usr/bin/env python3
"""Audit legacy vs answer-start tokens against saved continuations; no model loaded."""
import argparse
from collections import Counter
import json
from pathlib import Path

from answer_tokenization import TOKEN_CONVENTION, answer_tokens, divergent_pair
from compute_empirical_means import digest, load_records


def boundary_check(tokenizer, input_ids, answer):
    """Verify answer-start encoding agrees with full prompt+answer encoding."""
    text=tokenizer.decode(input_ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)
    if tokenizer.encode(text,add_special_tokens=False)!=input_ids:
        return 'prompt_roundtrip_failed'
    combined=tokenizer.encode(text+answer.strip(),add_special_tokens=False)
    if combined[:len(input_ids)]!=input_ids:
        return 'prompt_boundary_retokenized'
    return 'verified' if combined[len(input_ids):]==answer_tokens(tokenizer,answer) else 'different_continuation_tokens'


def audit_record(tokenizer,r):
    old=[tokenizer.encode(' '+r['gold_'+s].strip(),add_special_tokens=False) for s in ('a','b')]
    new=[answer_tokens(tokenizer,r['gold_'+s]) for s in ('a','b')]
    item=dict(id=str(r['id']),gold_a=r['gold_a'],gold_b=r['gold_b'],
              old_a_tokens=old[0],old_b_tokens=old[1],a_tokens=new[0],b_tokens=new[1],
              old_divergence=divergent_pair(*old),divergence=divergent_pair(*new))
    comparisons=[]
    for prefix in ('p','m','s0'):
        response=r.get(prefix+'_response');generated=r.get(prefix+'_token_ids') or []
        for side,previous,current in zip(('a','b'),old,new):
            # Exact spelling modulo outer whitespace only. No substring/alias inference.
            if isinstance(response,str) and response.strip()==r['gold_'+side].strip() and generated:
                comparisons.append(dict(context=prefix,side=side,actual_first=int(generated[0]),
                    old_first_matches=bool(previous and generated[0]==previous[0]),
                    new_first_matches=bool(current and generated[0]==current[0])))
    item['exact_answer_checks']=comparisons
    return item


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run_dir',type=Path,required=True)
    p.add_argument('--out_dir',type=Path,required=True)
    p.add_argument('--tokenizer');p.add_argument('--revision')
    args=p.parse_args()
    if args.out_dir.exists():p.error('Use a new output directory')
    run=json.loads((args.run_dir/'run.json').read_text())
    from transformers import AutoTokenizer
    name=args.tokenizer or run['args']['model_name']
    revision=args.revision or run.get('model_commit') or run['args'].get('revision')
    tokenizer=AutoTokenizer.from_pretrained(name,revision=revision)
    answers=args.run_dir/'responses.jsonl';records=load_records(answers)
    manifests={}
    for path in sorted(args.run_dir.glob('example_*/s_minus/manifest.json')):
        m=json.loads(path.read_text());sid=str(m['id'])
        if sid in manifests:raise ValueError('Duplicate manifest ID')
        manifests[sid]=m
    rows=[];checks=Counter();boundaries=Counter()
    for sid,r in records.items():
        row=audit_record(tokenizer,r)
        manifest=manifests.get(sid)
        row['boundary_checks']={side:boundary_check(tokenizer,manifest['input_ids'],r['gold_'+side])
            if manifest is not None else 'missing_manifest' for side in ('a','b')}
        boundaries.update(row['boundary_checks'].values())
        for c in row['exact_answer_checks']:
            checks['n_exact_answer_continuations']+=1
            for mode in ('old','new'):
                checks[mode+'_first_matches' if c[mode+'_first_matches'] else mode+'_first_mismatches']+=1
        rows.append(row)
    summary=dict(token_convention_id=TOKEN_CONVENTION,n_input=len(rows),
        changed_a_div=sum(r['old_divergence'][1]!=r['divergence'][1] for r in rows),
        changed_b_div=sum(r['old_divergence'][2]!=r['divergence'][2] for r in rows),
        generated_token_checks=dict(checks),prompt_boundary_checks=dict(boundaries),
        tokenizer=name,revision=revision,answers_sha256=digest(answers),
        note='Unobserved b continuations are boundary-checked, not empirically generated. '
             'Any non-verified boundary or remaining generated-token mismatch needs review before causal use.')
    args.out_dir.mkdir(parents=True)
    (args.out_dir/'audit.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    (args.out_dir/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
