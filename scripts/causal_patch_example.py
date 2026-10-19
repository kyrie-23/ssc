#!/usr/bin/env python3
"""One-example component interchange experiment using exact collected inputs.

Patches one MLP or attention-module output at the final prompt position during
prefill only. This localizes context-dependent effects, not a pure knowledge stream.
"""
from contextlib import contextmanager
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from compute_empirical_means import digest, load_records
from filter_behavioral_cases import label_record, normalize_text, soft_match

CONTEXTS=('s_minus','s_plus','s_null')
DIRECTIONS=(('s_minus','s_null','remove_context_effect'),
            ('s_null','s_minus','restore_context_effect'),
            ('s_plus','s_null','correct_context_control'))


def clean_flip(record):
    """Pre-intervention selection only, using whole decoded answers/actual IDs."""
    required=('gold_a','gold_b','m_response','p_response','s0_response')
    if not all(isinstance(record.get(k),str) for k in required): return False
    if label_record(record)['group']!='F_N': return False
    if normalize_text(record['m_response'])!=normalize_text(record['gold_b']): return False
    if normalize_text(record['p_response'])!=normalize_text(record['gold_a']): return False
    a,b=record.get('p_token_ids'),record.get('m_token_ids')
    if not a or not b or a[0]==b[0]: return False
    return not soft_match(record['s0_response'],record['gold_b'])


def choose_example(records,example_id=None):
    if example_id is not None:
        record=records[str(example_id)]
        if not clean_flip(record): raise ValueError('Requested ID is not an exact-answer, immediate-divergence flip with null not-b')
        return record
    candidates=[r for r in records.values() if clean_flip(r)]
    if not candidates: raise ValueError('No clean immediate-divergence flip found; inspect responses before relaxing criteria')
    # Up-front contrast criterion: prioritize redacted context returning a.
    candidates.sort(key=lambda r:not soft_match(r['s0_response'],r['gold_a']))
    return candidates[0]


def decoder_components(model,component):
    layers=getattr(getattr(model,'model',None),'layers',None)
    if layers is None: raise ValueError('Expected Qwen/Llama/Mistral-style model.model.layers')
    name={'mlp':'mlp','attention':'self_attn'}[component]
    return [getattr(layer,name) for layer in layers]


def tensor_output(output):
    return output[0] if isinstance(output,tuple) else output


@contextmanager
def patch_output(module,position,donor,*,mode='replace',reference=None,seed=42):
    """One output position, once per context; all other positions remain intact."""
    state={'calls':0,'edit_norm':0.}
    def hook(_module,_args,output):
        h=tensor_output(output)
        if state['calls'] or h.shape[1]<=position: return None
        original=h[0,position].detach().float()
        if mode=='replace':
            edited=donor.to(original.device,dtype=torch.float32)
        elif mode=='random':
            if reference is None: raise ValueError('Random control needs the recipient baseline activation')
            norm=torch.linalg.vector_norm(donor.float().cpu()-reference.float().cpu())
            gen=torch.Generator(device='cpu').manual_seed(seed)
            direction=torch.randn(donor.shape,generator=gen,dtype=torch.float32)
            direction=direction/torch.linalg.vector_norm(direction).clamp_min(1e-12)
            edited=original+(direction*norm).to(original.device)
        else: raise ValueError('Unknown patch mode')
        new=h.clone();new[0,position]=edited.to(h.dtype)
        state['calls']+=1
        state['edit_norm']=float(torch.linalg.vector_norm(new[0,position].float()-original))
        if isinstance(output,tuple): return (new,)+output[1:]
        return new
    handle=module.register_forward_hook(hook)
    try: yield state
    finally: handle.remove()


def exact_inputs(manifest,device):
    ids=manifest['input_ids'];mask=manifest['attention_mask']
    if not ids or len(ids)!=len(mask) or any(v!=1 for v in mask):
        raise ValueError('Pilot requires nonempty, unpadded batch-one collected inputs')
    return dict(input_ids=torch.tensor([ids],device=device,dtype=torch.long),
                attention_mask=torch.tensor([mask],device=device,dtype=torch.long))


def metrics(logits,a,b):
    logits=logits.detach().float()
    probs=logits.softmax(-1)
    return dict(logit_a=float(logits[a]),logit_b=float(logits[b]),
                margin_b_minus_a=float(logits[b]-logits[a]),
                prob_a=float(probs[a]),prob_b=float(probs[b]),argmax_id=int(logits.argmax()))


@torch.inference_mode()
def capture_baseline(model,inputs,modules,a,b):
    position=inputs['input_ids'].shape[1]-1
    activations={};handles=[]
    try:
        for layer,module in enumerate(modules,1):
            def save(_module,_args,output,layer=layer):
                activations[layer]=tensor_output(output)[0,position].detach().float().cpu()
            handles.append(module.register_forward_hook(save))
        output=model(**inputs,use_cache=False,return_dict=True)
        return activations,metrics(output.logits[0,-1],a,b)
    finally:
        for handle in handles: handle.remove()


@torch.inference_mode()
def generate(model,tokenizer,inputs,max_new_tokens):
    ids=model.generate(**inputs,max_new_tokens=max_new_tokens,do_sample=False,num_beams=1,
                       num_return_sequences=1,use_cache=True,return_dict_in_generate=False,
                       output_hidden_states=False,output_scores=False,output_attentions=False)
    answer=ids[0,inputs['input_ids'].shape[1]:].tolist()
    return answer,tokenizer.decode(answer,skip_special_tokens=True)


@torch.inference_mode()
def evaluate_patch(model,tokenizer,inputs,module,donor,a,b,max_new_tokens,*,mode='replace',reference=None,seed=42):
    position=inputs['input_ids'].shape[1]-1
    with patch_output(module,position,donor,mode=mode,reference=reference,seed=seed) as score_hook:
        output=model(**inputs,use_cache=False,return_dict=True)
        result=metrics(output.logits[0,-1],a,b)
    with patch_output(module,position,donor,mode=mode,reference=reference,seed=seed) as gen_hook:
        answer,text=generate(model,tokenizer,inputs,max_new_tokens)
    if score_hook['calls']!=1 or gen_hook['calls']!=1: raise RuntimeError('Patch did not fire exactly once in each run')
    return dict(result,generated_token_ids=answer,response=text,edit_norm=score_hook['edit_norm'])


def draw_results(rows,path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(17,5))
    for ax,(_,_,direction) in zip(axes,DIRECTIONS):
        for mode,style,color in (('replace','-','#2864B4'),('random',':','#777777')):
            selected=[r for r in rows if r['direction']==direction and r['mode']==mode]
            layers=sorted({r['layer'] for r in selected})
            values=[np.mean([r['delta_margin'] for r in selected if r['layer']==layer]) for layer in layers]
            ax.plot(layers,values,style,color=color,label=mode)
        ax.axhline(0,color='black',lw=.5);ax.grid(alpha=.2);ax.legend()
        ax.set_title(direction);ax.set_xlabel('Patched block (1-based)');ax.set_ylabel('Change in b−a first-token margin')
    fig.suptitle('One-example component interchange · matched-norm random control\nFinal prompt position only; descriptive localization, not evidence of two streams')
    fig.tight_layout(rect=(0,0,1,.87));fig.savefig(path,dpi=160);plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run_dir',type=Path,required=True)
    p.add_argument('--example_id')
    p.add_argument('--component',choices=('mlp','attention'),default='mlp')
    p.add_argument('--layers',nargs='+',type=int,help='1-based block numbers; default all blocks')
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--model_name')
    p.add_argument('--revision')
    p.add_argument('--random_repeats',type=int,default=1)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--select_only',action='store_true',help='Write a reviewable example selection without loading a model')
    p.add_argument('--out_dir',type=Path,required=True)
    args=p.parse_args()
    if args.out_dir.exists() or args.random_repeats<1: p.error('Use a new directory and positive random_repeats')
    run=json.loads((args.run_dir/'run.json').read_text())
    if run['status']!='COMPLETE': p.error('Source collection must be COMPLETE')
    records=load_records(args.run_dir/'responses.jsonl')
    record=choose_example(records,args.example_id)
    sid=str(record['id'])
    manifest_paths={}
    for path in sorted(args.run_dir.glob('example_*/s_minus/manifest.json')):
        if str(json.loads(path.read_text())['id'])==sid:
            manifest_paths={c:path.parent.parent/c/'manifest.json' for c in CONTEXTS}
            break
    if not manifest_paths: raise ValueError('No exact-input manifest for selected ID')
    manifests={c:json.loads(path.read_text()) for c,path in manifest_paths.items()}
    for c,m in manifests.items():
        if m['status']!='COMPLETE' or str(m['id'])!=sid: raise ValueError('Incomplete/mismatched source context')
    args.out_dir.mkdir(parents=True)
    selection=dict(record=record,manifests=manifests,
        criterion='Exact b under s−, exact a under s+, distinct first emitted IDs, s0 not-b; prefer s0 matching a',
        note='Selection precedes intervention; s0 matching a is not proof of a closed-book prior',
        source_hashes={str(path):digest(path) for path in [args.run_dir/'responses.jsonl',*manifest_paths.values()]})
    (args.out_dir/'selection.json').write_text(json.dumps(selection,indent=2)+'\n')
    print('Selected',sid,record['gold_a'],'versus',record['gold_b'],flush=True)
    if args.select_only: return
    from transformers import AutoModelForCausalLM,AutoTokenizer
    model_name=args.model_name or run['args']['model_name']
    revision=args.revision or run.get('model_commit') or run['args'].get('revision')
    tokenizer=AutoTokenizer.from_pretrained(model_name,revision=revision)
    dtype=run['args'].get('torch_dtype','bfloat16')
    model=AutoModelForCausalLM.from_pretrained(model_name,revision=revision,torch_dtype=getattr(torch,dtype)).to(args.device).eval()
    if model.generation_config.pad_token_id is None: model.generation_config.pad_token_id=tokenizer.eos_token_id
    modules=decoder_components(model,args.component)
    layers=args.layers or list(range(1,len(modules)+1))
    if len(set(layers))!=len(layers) or any(l<1 or l>len(modules) for l in layers): raise ValueError('Invalid block list')
    # Use ACTUAL immediate continuation token IDs, not leading-space gold encodings.
    a,b=int(record['p_token_ids'][0]),int(record['m_token_ids'][0])
    for token,answer in ((a,record['gold_a']),(b,record['gold_b'])):
        piece=normalize_text(tokenizer.decode([token],skip_special_tokens=True)).strip()
        if not piece or not normalize_text(answer).startswith(piece):
            raise ValueError('First emitted token is not a meaningful answer prefix; choose another ID')
    inputs={c:exact_inputs(m,args.device) for c,m in manifests.items()}
    baseline={};acts={};rows=[];checks=[]
    status=dict(status='RUNNING',example_id=sid,component=args.component,layers=layers,
                a_first_token=a,b_first_token=b,model_name=model_name,revision=revision,
                script_sha256=digest(Path(__file__)),torch_version=torch.__version__,
                interpretation='Context-dependent component effects, not isolated a/b knowledge streams')
    def save_status(): (args.out_dir/'status.json').write_text(json.dumps(status,indent=2)+'\n')
    save_status()
    try:
        for c in CONTEXTS:
            acts[c],baseline[c]=capture_baseline(model,inputs[c],modules,a,b)
            ids,text=generate(model,tokenizer,inputs[c],manifests[c]['max_new_tokens'])
            if ids!=manifests[c]['generated_token_ids']:
                raise ValueError(f'{c}: baseline does not reproduce collected generated IDs; check model/runtime before intervention')
            baseline[c].update(response=text,generated_token_ids=ids)
        (args.out_dir/'baseline.json').write_text(json.dumps(baseline,indent=2)+'\n')
        np.savez_compressed(args.out_dir/'baseline_component_outputs.npz',
                            **{c:torch.stack([acts[c][l] for l in range(1,len(modules)+1)]).numpy() for c in CONTEXTS})
        with (args.out_dir/'trials.jsonl').open('w') as stream:
            for layer in layers:
                module=modules[layer-1]
                # Same-context patch is an identity control for every recipient.
                for c in CONTEXTS:
                    pos=inputs[c]['input_ids'].shape[1]-1
                    with torch.inference_mode(), patch_output(module,pos,acts[c][layer]) as state:
                        out=model(**inputs[c],use_cache=False,return_dict=True)
                        measured=metrics(out.logits[0,-1],a,b)
                    error=abs(measured['margin_b_minus_a']-baseline[c]['margin_b_minus_a'])
                    if state['calls']!=1 or error>1e-5: raise RuntimeError(f'Identity patch failed at {c}/{layer}')
                    checks.append(dict(context=c,layer=layer,margin_error=error,edit_norm=state['edit_norm']))
                for recipient,donor,direction in DIRECTIONS:
                    for mode in ('replace','random'):
                        for repeat in range(1 if mode=='replace' else args.random_repeats):
                            result=evaluate_patch(model,tokenizer,inputs[recipient],module,acts[donor][layer],a,b,
                                manifests[recipient]['max_new_tokens'],mode=mode,reference=acts[recipient][layer],
                                seed=args.seed+1000*layer+repeat)
                            result.update(layer=layer,recipient=recipient,donor=donor,direction=direction,mode=mode,repeat=repeat,
                                delta_margin=result['margin_b_minus_a']-baseline[recipient]['margin_b_minus_a'],
                                soft_a=soft_match(result['response'],record['gold_a']),soft_b=soft_match(result['response'],record['gold_b']))
                            rows.append(result);stream.write(json.dumps(result)+'\n');stream.flush()
                (args.out_dir/'identity_checks.json').write_text(json.dumps(checks,indent=2)+'\n')
                print(f'Completed {args.component} block {layer}',flush=True)
        draw_results(rows,args.out_dir/'patch_effects.png')
        status['status']='COMPLETE'
    except Exception as exc:
        status.update(status='FAILED',error=f'{type(exc).__name__}: {exc}')
        raise
    finally: save_status()


if __name__=='__main__': main()
