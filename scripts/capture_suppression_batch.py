#!/usr/bin/env python3
"""Plan and capture a matched recollapse batch without reconstructing prompts."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from answer_tokenization import TOKEN_CONVENTION,answer_tokens
from audit_answer_tokenization import boundary_check
from causal_patch_example import exact_inputs
from compute_empirical_means import digest,load_records
from filter_behavioral_cases import label_record
from suppress_recollapse_example import evaluate


def make_plan(run_dir,candidates,max_examples=None,seed=42):
    run_dir,candidates=Path(run_dir),Path(candidates)
    run=json.loads((run_dir/'run.json').read_text())
    if run['status']!='COMPLETE':raise ValueError('Source collection not COMPLETE')
    scan=json.loads((candidates.parent/'summary.json').read_text())
    if scan.get('token_convention_id')!=TOKEN_CONVENTION:raise ValueError('Use corrected v2 candidates')
    response_hash=digest(run_dir/'responses.jsonl')
    if response_hash not in scan['hashes'].values():raise ValueError('Scanner source responses differ')
    records=load_records(run_dir/'responses.jsonl');rows=load_records(candidates)
    selected=[]
    for sid,c in rows.items():
        if not c['pilot_eligible']:continue
        r=records[sid]
        if label_record(r)['group']!='C' or any(c['gold_'+s]!=r['gold_'+s] for s in ('a','b')):
            raise ValueError('Candidate baseline behavior/gold mismatch')
        selected.append(c)
    total=len(selected)
    if max_examples is not None and total>max_examples:
        indices=sorted(np.random.default_rng(seed).choice(total,max_examples,replace=False).tolist())
        selected=[selected[i] for i in indices]
    if not selected:raise ValueError('No eligible recollapses')
    coverage={}
    for side in ('a','b'):
        counts=Counter(c[side+'_div'] for c in selected)
        coverage[side]=dict(counts={str(k):v for k,v in sorted(counts.items())},
            thresholds={str(n):dict(n_classes=sum(v>=n for v in counts.values()),
                                   n_examples=sum(v for v in counts.values() if v>=n)) for n in (2,3,5)})
    return dict(token_convention_id=TOKEN_CONVENTION,cohort='Baseline exclusive-soft C, both-readout immediate-token recollapse; construction not semantically reviewed',
        n_eligible=total,n_selected=len(selected),seed=seed,max_examples=max_examples,
        coverage=coverage,examples=selected,
        hashes={str(q):digest(q) for q in [run_dir/'run.json',run_dir/'responses.jsonl',candidates,
                                          candidates.parent/'summary.json']})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run_dir',type=Path,required=True)
    p.add_argument('--candidates',type=Path,help='v2 scanner candidates.jsonl; required with --plan_only')
    p.add_argument('--plan',type=Path,help='Previously written CPU plan.json; required for GPU capture')
    p.add_argument('--plan_only',action='store_true')
    p.add_argument('--max_examples',type=int)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--strengths',type=float,nargs='+',default=[1.])
    p.add_argument('--random_repeats',type=int,default=1)
    p.add_argument('--early_control',action='store_true')
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--out_dir',type=Path,required=True)
    args=p.parse_args()
    if args.max_examples is not None and args.max_examples<1:p.error('Positive max_examples required')
    if args.plan_only:
        if args.candidates is None or args.out_dir.exists():p.error('CPU plan needs --candidates and a new output directory')
        plan=make_plan(args.run_dir,args.candidates,args.max_examples,args.seed)
        args.out_dir.mkdir(parents=True);(args.out_dir/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
        print(json.dumps({k:v for k,v in plan.items() if k!='examples'},indent=2));return
    if args.plan is None:p.error('GPU capture needs --plan from a CPU planning run')
    if args.random_repeats<0 or not args.strengths or len(set(args.strengths))!=len(args.strengths) or any(not np.isfinite(v) or v<=0 for v in args.strengths):
        p.error('Unique positive finite strengths and nonnegative random_repeats required')
    plan=json.loads(args.plan.read_text());run=json.loads((args.run_dir/'run.json').read_text())
    if plan.get('token_convention_id')!=TOKEN_CONVENTION:raise ValueError('Legacy plan')
    for path in (args.run_dir/'run.json',args.run_dir/'responses.jsonl'):
        if digest(path) not in plan['hashes'].values():raise ValueError('Plan/collection source mismatch')
    config=dict(plan_sha256=digest(args.plan),strengths=args.strengths,random_repeats=args.random_repeats,
                early_control=args.early_control,seed=plan['seed'],script_sha256=digest(Path(__file__)))
    if args.out_dir.exists():
        if not args.resume:p.error('Use a new directory or --resume for the identical configuration')
        old=json.loads((args.out_dir/'status.json').read_text())
        if old['configuration']!=config:raise ValueError('Resume configuration differs')
    else:args.out_dir.mkdir(parents=True)
    status=dict(status='RUNNING',configuration=config,n_planned=len(plan['examples']),n_complete=0,
        source_run=str(args.run_dir),token_convention_id=TOKEN_CONVENTION,
        cohort=plan['cohort'],model_revision=run.get('model_commit') or run['args'].get('revision'))
    def save(): (args.out_dir/'status.json').write_text(json.dumps(status,indent=2)+'\n')
    save();records=load_records(args.run_dir/'responses.jsonl');manifests={}
    wanted={c['id'] for c in plan['examples']}
    for path in sorted(args.run_dir.glob('example_*/s_minus/manifest.json')):
        m=json.loads(path.read_text());sid=str(m['id'])
        if sid in wanted:
            if sid in manifests:raise ValueError('Duplicate manifest ID')
            if m['status']!='COMPLETE':raise ValueError('Incomplete manifest')
            manifests[sid]=(path,m)
    if set(manifests)!=wanted:raise ValueError('Plan/manifest coverage differs')
    from transformers import AutoTokenizer,AutoModelForCausalLM
    name=run['args']['model_name'];revision=status['model_revision']
    tokenizer=AutoTokenizer.from_pretrained(name,revision=revision)
    model=AutoModelForCausalLM.from_pretrained(name,revision=revision,
        torch_dtype=getattr(torch,run['args'].get('torch_dtype','bfloat16'))).to(args.device).eval()
    if model.config.model_type not in ('qwen2','llama','mistral'):raise ValueError('Unsupported architecture')
    if model.generation_config.pad_token_id is None:model.generation_config.pad_token_id=tokenizer.eos_token_id
    blocks=model.model.layers;head=model.get_output_embeddings().weight.detach()
    conditions=['baseline']+[f'D_lambda_{v:g}' for v in args.strengths]+[f'random_orthogonal_{i}' for i in range(args.random_repeats)]
    if args.early_control:conditions.append('early_window')
    status['conditions']=conditions;save()
    try:
        for index,candidate in enumerate(plan['examples']):
            sid=candidate['id'];folder=args.out_dir/f'example_{index:06d}'
            result_path=folder/'result.json';state_path=folder/'states.npz'
            if args.resume and result_path.exists():
                saved=json.loads(result_path.read_text())
                if saved['id']!=sid or saved['conditions']!=conditions or saved['states_sha256']!=digest(state_path):raise ValueError('Invalid checkpoint')
                status['n_complete']+=1;save();continue
            path,m=manifests[sid];r=records[sid]
            aa,bb=[answer_tokens(tokenizer,r['gold_'+s]) for s in ('a','b')]
            if aa!=candidate['a_tokens'] or bb!=candidate['b_tokens'] or aa[0]==bb[0]:raise ValueError(f'{sid}: token mismatch')
            if any(boundary_check(tokenizer,m['input_ids'],r['gold_'+s])!='verified' for s in ('a','b')):raise ValueError('Prompt boundary mismatch')
            if candidate['proposed_suppression_blocks']!=list(range(candidate['peak_layer']+1,len(blocks)+1)):raise ValueError('Invalid window')
            a,b=aa[0],bb[0];d=head[b].float()-head[a].float();d=d/d.norm()
            inp=exact_inputs(m,args.device);window=candidate['proposed_suppression_blocks'];max_new=m['max_new_tokens']
            arrays={};outcomes={}
            arrays['baseline'],outcomes['baseline']=evaluate(model,tokenizer,inp,blocks,[],d,0,a,b,max_new)
            if outcomes['baseline']['generated_token_ids']!=m['generated_token_ids']:raise ValueError(f'{sid}: baseline generation differs')
            noop,noop_result=evaluate(model,tokenizer,inp,blocks,window,d,0,a,b,max_new)
            if not np.array_equal(noop,arrays['baseline']) or noop_result['generated_token_ids']!=m['generated_token_ids']:raise ValueError('Zero-strength identity failed')
            settings=[(f'D_lambda_{v:g}',d,window,v) for v in args.strengths]
            gen=torch.Generator().manual_seed(plan['seed']+index)
            for j in range(args.random_repeats):
                axis=torch.randn(d.shape,generator=gen).to(d.device);axis-=torch.dot(axis,d)*d;axis/=axis.norm()
                settings.append((f'random_orthogonal_{j}',axis,window,args.strengths[0]))
            if args.early_control:settings.append(('early_window',d,list(range(1,len(window)+1)),args.strengths[0]))
            for label,axis,layers,strength in settings:
                arrays[label],outcomes[label]=evaluate(model,tokenizer,inp,blocks,layers,axis,strength,a,b,max_new)
            for label,result in outcomes.items():
                behavioral=label_record(dict(r,m_response=result['response']))
                result.update(post_group=behavioral['group'],condition=label)
            folder.mkdir(exist_ok=True)
            np.savez(state_path,**arrays)  # no costly compression; per-example recovery checkpoint
            result=dict(id=sid,baseline_group='C',a_div=a,b_div=b,window=window,
                conditions=conditions,outcomes=outcomes,states_sha256=digest(state_path),manifest_sha256=digest(path))
            result_path.write_text(json.dumps(result,indent=2)+'\n')
            status['n_complete']+=1;save()
            print(f'{status["n_complete"]}/{len(plan["examples"])} {sid}: '+', '.join(f'{k}={v["response"]!r}' for k,v in outcomes.items()),flush=True)
        results=[json.loads((args.out_dir/f'example_{i:06d}/result.json').read_text()) for i in range(len(plan['examples']))]
        combined=dict(ids=np.array([r['id'] for r in results]),groups=np.array([r['baseline_group'] for r in results]),
                      a_div=np.array([r['a_div'] for r in results]),b_div=np.array([r['b_div'] for r in results]))
        for c in conditions:
            pieces=[]
            for i in range(len(results)):
                with np.load(args.out_dir/f'example_{i:06d}/states.npz',allow_pickle=False) as z:pieces.append(z[c])
            combined['H_'+c]=np.stack(pieces)
        np.savez(args.out_dir/'states.npz',**combined)
        tokens=np.unique(np.concatenate([combined['a_div'],combined['b_div']]))
        np.savez(args.out_dir/'weights.npz',token_ids=tokens,weights=head[tokens.tolist()].float().cpu().numpy())
        (args.out_dir/'responses.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in results))
        (args.out_dir/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
        status['post_groups']={c:dict(Counter(r['outcomes'][c]['post_group'] for r in results)) for c in conditions}
        status['status']='COMPLETE';save()
    except Exception as exc:status.update(status='FAILED',error=str(exc));save();raise


if __name__=='__main__':main()
