#!/usr/bin/env python3
"""One-example negative-D residual suppression with exact saved prompt inputs."""
import argparse
from contextlib import contextmanager
import csv
import json
from pathlib import Path

import numpy as np
import torch

from answer_tokenization import TOKEN_CONVENTION, answer_tokens, require_current_convention
from audit_answer_tokenization import boundary_check
from causal_patch_example import exact_inputs, generate, metrics, tensor_output
from compute_empirical_means import digest, get_mean, load_records
from filter_behavioral_cases import label_record, soft_match
from find_recollapse_examples import normalized_states


@contextmanager
def suppress_updates(blocks, window, position, direction, strength):
    """Edit final prompt position once per selected block; decode is untouched."""
    handles=[];events={};inputs={}
    d=direction.detach().float()
    d=d/torch.linalg.vector_norm(d).clamp_min(1e-12)
    for number in window:
        module=blocks[number-1]
        def before(_module,args,number=number,**kwargs):
            if number in events:return
            h=args[0] if args else kwargs['hidden_states']
            if h.shape[1]>position:inputs[number]=h[0,position].detach().float().clone()
        def pre(_module,args,kwargs,number=number):before(_module,args,number,**kwargs)
        def after(_module,args,output,number=number):
            if number in events or number not in inputs:return
            h=tensor_output(output)
            delta=h[0,position].float()-inputs.pop(number)
            axis=d.to(delta.device)
            projection=torch.dot(delta,axis)
            correction=-strength*projection.clamp(max=0)*axis
            events[number]=dict(projection_before=float(projection),
                requested_edit_norm=float(torch.linalg.vector_norm(correction)))
            if strength==0 or float(projection)>=0:return  # exact identity, no roundoff edit
            new=h.clone();new[0,position]=(h[0,position].float()+correction).to(h.dtype)
            events[number]['actual_edit_norm']=float(torch.linalg.vector_norm(new[0,position].float()-h[0,position].float()))
            return (new,)+output[1:] if isinstance(output,tuple) else new
        handles.append(module.register_forward_pre_hook(pre,with_kwargs=True))
        handles.append(module.register_forward_hook(after))
    try:yield events
    finally:
        for handle in handles:handle.remove()


@torch.inference_mode()
def evaluate(model,tokenizer,inputs,blocks,window,direction,strength,a,b,max_new_tokens):
    pos=inputs['input_ids'].shape[1]-1
    with suppress_updates(blocks,window,pos,direction,strength) as scoring:
        output=model(**inputs,use_cache=False,output_hidden_states=True,return_dict=True)
        h=np.stack([v[0,pos].float().cpu().numpy() for v in output.hidden_states])
        result=metrics(output.logits[0,-1],a,b)
        result['rank_a']=int((output.logits[0,-1]>output.logits[0,-1,a]).sum())+1
        result['rank_b']=int((output.logits[0,-1]>output.logits[0,-1,b]).sum())+1
    with suppress_updates(blocks,window,pos,direction,strength) as generating:
        ids,text=generate(model,tokenizer,inputs,max_new_tokens)
    if set(scoring)!=set(window) or set(generating)!=set(window):
        raise RuntimeError('Suppression did not fire exactly at every selected prompt position')
    result.update(response=text,generated_token_ids=ids,edits=scoring)
    return h,result


def cosine(a,b):
    norm=np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1)
    return np.divide((a*b).sum(-1),norm,out=np.full(norm.shape,np.nan),where=norm>1e-10)


def load_prototypes(folder,run_dir,sid,baseline,a,b):
    metadata=json.loads((folder/'metadata.json').read_text());require_current_convention(metadata)
    if metadata['state']!='s_minus' or digest(run_dir/'readouts/s_minus.npz') not in metadata['inputs'].values():
        raise ValueError('Prototype bank must match the exact baseline s-minus cache')
    result={};counts={};center=None
    for side,token in [('a',a),('b',b)]:
        with np.load(folder/f'token_{side}.npz',allow_pickle=False) as z:pool={k:z[k] for k in z.files}
        # Exclude the ORIGINAL cached state, never a rerun/intervened state.
        mean,count=get_mean(pool,str(token),exclude_id=sid,exclude_state=baseline)
        result[side]=mean;counts[side]=count
        if center is None:
            member=np.flatnonzero(pool['ids']==sid)
            subtract=bool(len(member) and pool['class_index'][member[0]]>=0)
            remaining=int(pool['n_reference'])-int(subtract)
            if remaining<1:raise ValueError('No reference center after query exclusion')
            center=(pool['global_sum']-(baseline if subtract else 0))/remaining
    return result,counts,center


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run_dir',type=Path,required=True)
    p.add_argument('--selection',type=Path,required=True,help='v2 selected.json, or candidates.jsonl with --example_id')
    p.add_argument('--example_id',help='Select this ID from --selection candidates.jsonl')
    p.add_argument('--means_dir',type=Path,help='Optional rebuilt v2 baseline token prototypes')
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--strengths',type=float,nargs='+',default=[1.,2.])
    p.add_argument('--random_repeats',type=int,default=3)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--out_dir',type=Path,required=True)
    args=p.parse_args()
    if args.out_dir.exists() or args.random_repeats<1 or any(not np.isfinite(v) or v<=0 for v in args.strengths):
        p.error('New output directory, positive finite strengths and random_repeats required')
    selection=load_records(args.selection)[args.example_id] if args.example_id else json.loads(args.selection.read_text())
    sid=selection['id']
    if not selection['pilot_eligible']:raise ValueError('Selection must be pilot eligible')
    run=json.loads((args.run_dir/'run.json').read_text())
    if run['status']!='COMPLETE':raise ValueError('Source must be COMPLETE')
    record=load_records(args.run_dir/'responses.jsonl')[sid]
    if label_record(record)['group']!='C':raise ValueError('Source is not an exclusive soft collapse')
    if record['gold_a']!=selection['gold_a'] or record['gold_b']!=selection['gold_b']:raise ValueError('Gold identities changed')
    manifest=None
    for path in sorted(args.run_dir.glob('example_*/s_minus/manifest.json')):
        m=json.loads(path.read_text())
        if str(m['id'])==sid:manifest=m;manifest_path=path;break
    if manifest is None or manifest['status']!='COMPLETE':raise ValueError('Missing completed exact-input manifest')
    from transformers import AutoModelForCausalLM,AutoTokenizer
    name=run['args']['model_name'];revision=run.get('model_commit') or run['args'].get('revision')
    tokenizer=AutoTokenizer.from_pretrained(name,revision=revision)
    aa,bb=[answer_tokens(tokenizer,record['gold_'+s]) for s in ('a','b')]
    if not aa or not bb or aa[0]==bb[0] or aa!=selection['a_tokens'] or bb!=selection['b_tokens']:
        raise ValueError('Selection tokens do not match immediate answer-start divergence')
    for side in ('a','b'):
        if boundary_check(tokenizer,manifest['input_ids'],record['gold_'+side])!='verified':
            raise ValueError('Gold answer fails prompt-boundary tokenization check')
    if not record.get('m_token_ids') or record['m_token_ids'][0]!=aa[0]:raise ValueError('Generated a token mismatch')
    dtype=getattr(torch,run['args'].get('torch_dtype','bfloat16'))
    model=AutoModelForCausalLM.from_pretrained(name,revision=revision,torch_dtype=dtype).to(args.device).eval()
    if model.config.model_type not in ('qwen2','llama','mistral'):raise ValueError('Unsupported decoder/norm architecture')
    if model.generation_config.pad_token_id is None:model.generation_config.pad_token_id=tokenizer.eos_token_id
    blocks=model.model.layers;window=selection['proposed_suppression_blocks']
    if window!=list(range(selection['peak_layer']+1,len(blocks)+1)) or not window:raise ValueError('Invalid post-peak window')
    weights=model.get_output_embeddings().weight.detach()
    a,b=aa[0],bb[0];direction=weights[b].float()-weights[a].float();direction=direction/direction.norm()
    inp=exact_inputs(manifest,args.device)
    args.out_dir.mkdir(parents=True)
    status=dict(status='RUNNING',example_id=sid,window=window,token_convention_id=TOKEN_CONVENTION,
        strengths=args.strengths,revision=revision,seed=args.seed,random_repeats=args.random_repeats,
        note='Single-example output-head cosine is NOT class-based NC3; no NC1 can be estimated from one example.',
        hashes={str(q):digest(q) for q in [args.selection,args.run_dir/'responses.jsonl',manifest_path,Path(__file__)]})
    def save(): (args.out_dir/'status.json').write_text(json.dumps(status,indent=2)+'\n')
    save()
    try:
        # Baseline and zero-strength are separate runs. Verify generated IDs and states.
        original,base=evaluate(model,tokenizer,inp,blocks,[],direction,0,a,b,manifest['max_new_tokens'])
        if base['generated_token_ids']!=manifest['generated_token_ids']:raise ValueError('Baseline does not reproduce collected generation')
        noop,check=evaluate(model,tokenizer,inp,blocks,window,direction,0,a,b,manifest['max_new_tokens'])
        if check['generated_token_ids']!=base['generated_token_ids'] or not np.array_equal(noop,original):raise ValueError('Zero-strength identity failed')
        prototypes=None;counts=None;center=None
        if args.means_dir:
            with np.load(args.run_dir/'readouts/s_minus.npz',allow_pickle=False) as z:
                found=np.flatnonzero(z['ids']==sid)
                if len(found)!=1:raise ValueError('Missing/duplicate baseline cached ID')
                cached=z['H_s_minus'][found[0]]
            prototypes,counts,center=load_prototypes(args.means_dir,args.run_dir,sid,cached,a,b)
            status['prototype_counts_after_loo']=counts
            status['prototype_metadata_sha256']=digest(args.means_dir/'metadata.json')
        arrays={};rows=[];baseline_h=original[1:].astype(float)
        norm=model.model.norm.weight.detach().float().cpu();head=weights[[*aa,*bb]].float().cpu()
        d=direction.cpu().numpy().astype(float)
        def record_condition(condition,h,result):
            arrays[condition]=h
            raw=h[1:].astype(float)
            lens=(normalized_states(raw,norm,model.config.rms_norm_eps)@head.T).numpy()
            mean=lens[:,len(aa):].mean(1)-lens[:,:len(aa)].mean(1)
            wa,wb=weights[a].float().cpu().numpy(),weights[b].float().cpu().numpy()
            ca,cb=cosine(raw,wa),cosine(raw,wb)
            diff=raw-baseline_h;parallel=diff@d;perp=diff-parallel[:,None]*d
            proto_scores={}
            if prototypes is not None:
                q=raw-center[1:];q_perp=q-(q@d)[:,None]*d
                for side,mu in prototypes.items():
                    if mu is None:continue
                    target=mu[1:]-center[1:]
                    proto_scores[side]=cosine(q,target)
                    proto_scores[side+'_perp']=cosine(q_perp,target-(target@d)[:,None]*d)
            for i in range(len(raw)):
                row=dict(condition=condition,layer=i+1,output_cosine_a=float(ca[i]),output_cosine_b=float(cb[i]),
                    mean_token_margin=float(mean[i]),div_token_margin=float(lens[i,len(aa)]-lens[i,0]),
                    delta_parallel=float(parallel[i]),delta_perp_norm=float(np.linalg.norm(perp[i])),
                    **{f'prototype_cosine_{key}':float(value[i]) for key,value in proto_scores.items()})
                rows.append(row)
            result.update(condition=condition,soft_a=soft_match(result['response'],record['gold_a']),
                          soft_b=soft_match(result['response'],record['gold_b']))
            return result
        with (args.out_dir/'results.jsonl').open('w') as stream:
            stream.write(json.dumps(record_condition('baseline',original,base))+'\n');stream.flush()
            conditions=[]
            for strength in args.strengths:
                conditions.append((f'D_lambda_{strength:g}',direction,window,strength))
            # Primary-strength controls: early equal-count window and random orthogonal axes.
            primary=args.strengths[0];early=list(range(1,len(window)+1))
            conditions.append(('early_window',direction,early,primary))
            gen=torch.Generator().manual_seed(args.seed)
            for seed in range(args.random_repeats):
                r=torch.randn(direction.shape,generator=gen).to(direction.device)
                r=r-torch.dot(r,direction)*direction;r=r/r.norm()
                conditions.append((f'random_orthogonal_{seed}',r,window,primary))
            for label,axis,layers,strength in conditions:
                h,result=evaluate(model,tokenizer,inp,blocks,layers,axis,strength,a,b,manifest['max_new_tokens'])
                result.update(window=layers,strength=strength)
                stream.write(json.dumps(record_condition(label,h,result))+'\n');stream.flush()
                np.savez_compressed(args.out_dir/'states.npz',**arrays)
                print(label,result['response'],result['margin_b_minus_a'],flush=True)
        np.savez_compressed(args.out_dir/'states.npz',**arrays)
        with (args.out_dir/'geometry.csv').open('w') as stream:
            writer=csv.DictWriter(stream,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from plot_cache_utils import label_layers
        fields=['div_token_margin','output_cosine_a','output_cosine_b','delta_perp_norm']
        if prototypes is not None:fields+=list(k for k in rows[0] if k.startswith('prototype_cosine'))
        fig,axes=plt.subplots(len(fields),1,figsize=(11,3*len(fields)),squeeze=False)
        for ax,key in zip(axes[:,0],fields):
            for label in arrays:
                subset=[r for r in rows if r['condition']==label]
                ax.plot([r['layer'] for r in subset],[r[key] for r in subset],label=label,
                        ls=':' if label.startswith('random') else '-')
            ax.axvspan(window[0]-.5,window[-1]+.5,alpha=.06,color='gray')
            ax.set_ylabel(key);ax.grid(alpha=.2);label_layers(ax,np.arange(1,len(blocks)+1))
        axes[0,0].legend(fontsize=8);fig.suptitle(f'{sid} · negative-D suppression · single-example diagnostics, not class NC3')
        fig.tight_layout();fig.savefig(args.out_dir/'geometry.png',dpi=150);plt.close(fig)
        status['status']='COMPLETE';status['zero_strength_identity_passed']=True;save()
    except Exception as exc:
        status.update(status='FAILED',error=str(exc));save();raise


if __name__=='__main__':main()
