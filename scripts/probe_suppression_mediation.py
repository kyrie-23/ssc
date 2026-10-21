#!/usr/bin/env python3
"""Transfer final post-normalization D/perpendicular coordinates with recipient caches."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from answer_tokenization import answer_tokens
from audit_answer_tokenization import boundary_check
from causal_patch_example import exact_inputs, generate, metrics, patch_output
from compute_empirical_means import digest, load_records
from filter_behavioral_cases import soft_match
from suppress_recollapse_example import suppress_updates


def hybrid_vectors(baseline,suppressed,direction):
    d=direction.float();d=d/d.norm()
    b,s=baseline.float(),suppressed.float()
    return dict(baseline_state=b,suppressed_state=s,
                baseline_perp_suppressed_D=b+torch.dot(s-b,d)*d,
                suppressed_perp_baseline_D=s+torch.dot(b-s,d)*d)


@torch.inference_mode()
def evaluate_hybrid(model,tokenizer,inputs,window,direction,strength,a,b,max_new_tokens,vector=None):
    pos=inputs['input_ids'].shape[1]-1;blocks=model.model.layers
    # Even zero-strength runs retain the same hook lifecycle.
    with suppress_updates(blocks,window,pos,direction,strength):
        if vector is None:
            out=model(**inputs,use_cache=False,return_dict=True)
            calls=None
        else:
            with patch_output(model.model.norm,pos,vector) as patch:
                out=model(**inputs,use_cache=False,return_dict=True)
            calls=patch['calls']
        result=metrics(out.logits[0,-1],a,b)
        for side,token in [('a',a),('b',b)]:result['rank_'+side]=int((out.logits[0,-1]>out.logits[0,-1,token]).sum())+1
    with suppress_updates(blocks,window,pos,direction,strength):
        if vector is None:ids,text=generate(model,tokenizer,inputs,max_new_tokens);gen_calls=None
        else:
            with patch_output(model.model.norm,pos,vector) as patch:
                ids,text=generate(model,tokenizer,inputs,max_new_tokens)
            gen_calls=patch['calls']
    if vector is not None and (calls!=1 or gen_calls!=1):raise ValueError('Final-state patch did not fire once per prefill')
    return dict(result,response=text,generated_token_ids=ids)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('run_dir','suppression_dir','out_dir'):p.add_argument('--'+arg,type=Path,required=True)
    p.add_argument('--condition',default='D_lambda_1')
    p.add_argument('--device',default='cuda:0')
    args=p.parse_args()
    if args.out_dir.exists():p.error('Use a new output directory')
    status=json.loads((args.suppression_dir/'status.json').read_text())
    if status['status']!='COMPLETE':raise ValueError('Source suppression must be COMPLETE')
    original_results=load_records_by_condition(args.suppression_dir/'results.jsonl')
    selected=original_results[args.condition]
    if not args.condition.startswith('D_lambda_'):raise ValueError('Select a real D suppression condition')
    strength=float(selected['strength']);sid=status['example_id']
    run=json.loads((args.run_dir/'run.json').read_text())
    if run['status']!='COMPLETE' or digest(args.run_dir/'responses.jsonl') not in status['hashes'].values():raise ValueError('Source collection mismatch')
    record=load_records(args.run_dir/'responses.jsonl')[sid]
    manifest=None
    for path in sorted(args.run_dir.glob('example_*/s_minus/manifest.json')):
        r=json.loads(path.read_text())
        if str(r['id'])==sid:manifest=r;manifest_path=path;break
    if manifest is None or manifest['status']!='COMPLETE':raise ValueError('Missing manifest')
    from transformers import AutoModelForCausalLM,AutoTokenizer
    name=run['args']['model_name'];revision=status.get('revision')
    tokenizer=AutoTokenizer.from_pretrained(name,revision=revision)
    tokens={side:answer_tokens(tokenizer,record['gold_'+side]) for side in ('a','b')}
    if not tokens['a'] or not tokens['b'] or tokens['a'][0]==tokens['b'][0]:raise ValueError('Not immediate-divergence answers')
    for side in ('a','b'):
        if boundary_check(tokenizer,manifest['input_ids'],record['gold_'+side])!='verified':raise ValueError('Token boundary check failed')
    model=AutoModelForCausalLM.from_pretrained(name,revision=revision,
        torch_dtype=getattr(torch,run['args'].get('torch_dtype','bfloat16'))).to(args.device).eval()
    if model.generation_config.pad_token_id is None:model.generation_config.pad_token_id=tokenizer.eos_token_id
    a,b=tokens['a'][0],tokens['b'][0];head=model.get_output_embeddings().weight.detach()
    d=head[b].float()-head[a].float();d=d/d.norm()
    with np.load(args.suppression_dir/'states.npz',allow_pickle=False) as z:
        baseline=torch.from_numpy(z['baseline'][-1]).to(args.device)
        suppressed=torch.from_numpy(z[args.condition][-1]).to(args.device)
    vectors=hybrid_vectors(baseline,suppressed,d)
    inputs=exact_inputs(manifest,args.device);window=selected['window'];max_new=manifest['max_new_tokens']
    args.out_dir.mkdir(parents=True)
    report=dict(status='RUNNING',example_id=sid,condition=args.condition,revision=revision,
        patch_location='Final normalization OUTPUT, final prompt position only; not normalized again',
        cache_policy='Baseline or suppressed recipient run retains its own prefill KV cache; hybrid changes no prompt K/V directly.',
        warning='Pairwise D margin transfer is algebraically expected. Full-vocabulary winner, full response and cache dependence are outcomes.',
        qualification='Hybrid states may be off the usual final-normalization manifold; this tests intervention mediation, not two streams.',
        hashes={str(q):digest(q) for q in [args.suppression_dir/'states.npz',args.suppression_dir/'results.jsonl',
            manifest_path,args.run_dir/'run.json',Path(__file__)]})
    def save(): (args.out_dir/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    save();results=[]
    try:
        for recipient,lam in [('baseline',0.),('suppressed',strength)]:
            expected=original_results['baseline' if recipient=='baseline' else args.condition]
            rerun=evaluate_hybrid(model,tokenizer,inputs,window,d,lam,a,b,max_new)
            if rerun['generated_token_ids']!=expected['generated_token_ids']:
                raise ValueError(f'{recipient} recipient does not reproduce source response')
            for vector_name,vector in vectors.items():
                result=evaluate_hybrid(model,tokenizer,inputs,window,d,lam,a,b,max_new,vector)
                identity=(recipient=='baseline' and vector_name=='baseline_state') or (recipient=='suppressed' and vector_name=='suppressed_state')
                if identity and (result['generated_token_ids']!=rerun['generated_token_ids'] or
                    abs(result['margin_b_minus_a']-rerun['margin_b_minus_a'])>1e-5):raise ValueError('Own-state identity patch failed')
                result.update(recipient_cache=recipient,vector=vector_name,identity_control=identity,
                    soft_a=soft_match(result['response'],record['gold_a']),soft_b=soft_match(result['response'],record['gold_b']))
                results.append(result)
                (args.out_dir/'results.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in results))
                print(recipient,vector_name,repr(result['response']),result['margin_b_minus_a'],flush=True)
        np.savez_compressed(args.out_dir/'hybrid_vectors.npz',direction=d.cpu().numpy(),
                            **{k:v.cpu().numpy() for k,v in vectors.items()})
        report['status']='COMPLETE';report['identity_controls_passed']=True;save()
    except Exception as exc:report.update(status='FAILED',error=str(exc));save();raise


def load_records_by_condition(path):
    rows={}
    for line in path.read_text().splitlines():
        if not line.strip():continue
        row=json.loads(line);key=row['condition']
        if key in rows:raise ValueError('Duplicate suppression condition')
        rows[key]=row
    return rows


if __name__=='__main__':main()
