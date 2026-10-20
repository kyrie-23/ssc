#!/usr/bin/env python3
"""Find baseline s-minus recollapses from cached states; no generation/model forward."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np
import torch

from compute_empirical_means import digest, load_records, validate_ids
from filter_behavioral_cases import label_record, soft_match
from plot_cached_nc import resolve_checkpoint
from answer_tokenization import TOKEN_CONVENTION, answer_tokens
from audit_answer_tokenization import boundary_check


def assess(mean_margin, div_margin, min_peak=.5):
    """Embedding excluded. Peak precedes final, normalized state. Layers are 1-based."""
    mean_margin, div_margin = np.asarray(mean_margin), np.asarray(div_margin)
    if mean_margin.ndim != 1 or mean_margin.shape != div_margin.shape or len(mean_margin) < 2:
        raise ValueError('Need matching trajectories with >=2 block outputs')
    if not np.isfinite(mean_margin).all() or not np.isfinite(div_margin).all():
        raise ValueError('Nonfinite trajectory')
    peak = int(np.argmax(mean_margin[:-1]))
    return dict(recollapse=bool(mean_margin[peak] > min_peak and mean_margin[-1] < 0),
                peak_layer=peak+1, peak_margin=float(mean_margin[peak]),
                final_margin=float(mean_margin[-1]),
                positive_intermediate_layers=(np.flatnonzero(mean_margin[:-1]>0)+1).tolist(),
                div_recollapse=bool(div_margin[:-1].max()>min_peak and div_margin[-1]<0),
                div_peak_margin=float(div_margin[:-1].max()), div_final_margin=float(div_margin[-1]),
                proposed_suppression_blocks=list(range(peak+2,len(mean_margin)+1)))


def read_weight(folder, key, tokens=None):
    from safetensors import safe_open
    index=folder/'model.safetensors.index.json'
    shard=json.loads(index.read_text())['weight_map'][key] if index.exists() else 'model.safetensors'
    with safe_open(str(folder/shard),framework='pt') as f:
        if tokens is None: return f.get_tensor(key).float()
        view=f.get_slice(key)
        return torch.stack([view[t:t+1][0] for t in tokens]).float()


def normalized_states(h, weight, eps):
    """HF caches already include final norm in the last state; do not apply it twice."""
    h=torch.as_tensor(h,dtype=torch.float32).clone()
    h[:-1]=h[:-1]*torch.rsqrt(h[:-1].square().mean(-1,keepdim=True)+eps)*weight
    return h


def draw(selected, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from plot_cache_utils import label_layers
    fig,axes=plt.subplots(len(selected),1,figsize=(11,3.7*len(selected)),squeeze=False)
    for ax,r in zip(axes[:,0],selected):
        x=np.arange(1,len(r['mean_margin'])+1)
        ax.plot(x,r['mean_margin'],label='Mean answer-token logit: b − a')
        ax.plot(x,r['div_margin'],label='First-divergent-token logit: b − a',ls='--')
        ax.axvline(r['peak_layer'],color='gray',ls=':',label='Mean-answer evidence peak')
        ax.axhline(0,color='black',lw=.7); ax.grid(alpha=.2); ax.legend(fontsize=8)
        ax.set_title(f"{r['id']} · a={r['gold_a']} · b={r['gold_b']}")
        label_layers(ax,x);ax.set_ylabel('Logit margin')
    fig.tight_layout();fig.savefig(path,dpi=150);plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run_dir',type=Path,required=True)
    source=p.add_mutually_exclusive_group(required=True)
    source.add_argument('--model_name');source.add_argument('--model_dir',type=Path)
    p.add_argument('--revision')
    p.add_argument('--min_peak_margin',type=float,default=.5,help='Exploratory mean-token logit peak threshold; not a significance test')
    p.add_argument('--top_k',type=int,default=5)
    p.add_argument('--out_dir',type=Path,required=True)
    args=p.parse_args()
    if args.out_dir.exists() or args.top_k<1 or args.min_peak_margin<0:
        p.error('Use a new directory, positive top_k, and nonnegative margin threshold')
    run_path=args.run_dir/'run.json';run=json.loads(run_path.read_text())
    if run['status']!='COMPLETE': p.error('Source collection must be COMPLETE')
    revision=args.revision or run.get('model_commit') or run['args'].get('revision')
    folder=resolve_checkpoint(args.model_dir,args.model_name,revision)
    from transformers import AutoConfig, AutoTokenizer
    # Config and tokenizer may not be present beside a head-only Hub download.
    source_name=args.model_name or str(folder)
    config=AutoConfig.from_pretrained(source_name,revision=revision)
    if config.model_type not in ('qwen2','llama','mistral'):
        raise ValueError('Only Qwen2/Llama/Mistral RMSNorm checkpoints are supported')
    tokenizer=AutoTokenizer.from_pretrained(source_name,revision=revision)
    if args.model_name and not (folder/'model.safetensors').exists():
        from huggingface_hub import hf_hub_download
        mapping=json.loads((folder/'model.safetensors.index.json').read_text())['weight_map']
        hf_hub_download(args.model_name,mapping['model.norm.weight'],revision=folder.name)
    norm=read_weight(folder,'model.norm.weight')
    response_path=args.run_dir/'responses.jsonl'
    records=load_records(response_path)
    cache=args.run_dir/'readouts/s_minus.npz'
    with np.load(cache,allow_pickle=False) as z:
        ids=validate_ids(z['ids']);states=z['H_s_minus']
        if 'ok_s_minus' in z and not z['ok_s_minus'].all(): raise ValueError('Cache contains failed states')
    if set(ids)!=set(records): raise ValueError('Response/cache coverage differs')
    if states.ndim!=3 or states.shape!=(len(ids),config.num_hidden_layers+1,config.hidden_size):
        raise ValueError('State dimensions do not match checkpoint')
    if not np.isfinite(states).all(): raise ValueError('Nonfinite states')
    candidates=[];reasons=Counter();all_tokens=set()
    for i,sid in enumerate(ids):
        r=records[sid]
        if label_record(r)['group']!='C': reasons['not_exclusive_soft_collapse']+=1;continue
        if not soft_match(r.get('p_response',''),r['gold_a']) or soft_match(r.get('p_response',''),r['gold_b']):
            reasons['splus_not_exclusive_a']+=1;continue
        aa=answer_tokens(tokenizer,r['gold_a'])
        bb=answer_tokens(tokenizer,r['gold_b'])
        if not aa or not bb: reasons['empty_gold_tokens']+=1;continue
        j=next((j for j,(a,b) in enumerate(zip(aa,bb)) if a!=b),None)
        if j is None: reasons['no_two_divergent_tokens']+=1;continue
        candidates.append((i,r,aa,bb,j));all_tokens.update(aa+bb)
    if not candidates: raise ValueError(f'No eligible baseline collapses: {dict(reasons)}')
    tokens=sorted(all_tokens);weights=read_weight(folder,'lm_head.weight',tokens)
    lookup={t:i for i,t in enumerate(tokens)}
    results=[]
    manifests={}
    for path in sorted(args.run_dir.glob('example_*/s_minus/manifest.json')):
        manifest=json.loads(path.read_text())
        if str(manifest['id']) in manifests: raise ValueError('Duplicate manifest ID')
        manifests[str(manifest['id'])]=manifest
    with torch.inference_mode():
        for i,r,aa,bb,j in candidates:
            h=normalized_states(states[i,1:],norm,config.rms_norm_eps)
            logits=(h@weights.T).numpy()
            mean=logits[:,[lookup[t] for t in bb]].mean(1)-logits[:,[lookup[t] for t in aa]].mean(1)
            div=logits[:,lookup[bb[j]]]-logits[:,lookup[aa[j]]]
            item=dict(id=str(r['id']),gold_a=r['gold_a'],gold_b=r['gold_b'],
                m_response=r['m_response'],p_response=r['p_response'],s0_response=r.get('s0_response'),
                a_tokens=aa,b_tokens=bb,divergence_index=j,a_div=aa[j],b_div=bb[j],
                immediate_divergence=j==0,mean_margin=mean.tolist(),div_margin=div.tolist(),
                **assess(mean,div,args.min_peak_margin))
            # Check no-leading-space encoding too: token conventions can differ at generation.
            bare_a=tokenizer.encode(r['gold_a'].strip(),add_special_tokens=False)
            bare_b=tokenizer.encode(r['gold_b'].strip(),add_special_tokens=False)
            item['bare_first_tokens_differ']=bool(bare_a and bare_b and bare_a[0]!=bare_b[0])
            actual=r.get('m_token_ids') or [];support=r.get('p_token_ids') or []
            item['a_div_matches_actual_first_a']=bool(support and support[0]==aa[j])
            manifest=manifests.get(str(r['id']))
            item['boundary_checks']={side:boundary_check(tokenizer,manifest['input_ids'],r['gold_'+side])
                if manifest is not None else 'missing_manifest' for side in ('a','b')}
            item['pilot_eligible']=bool(item['recollapse'] and item['div_recollapse'] and j==0
                and item['bare_first_tokens_differ'] and item['a_div_matches_actual_first_a']
                and actual and actual[0]==aa[j]
                and all(v=='verified' for v in item['boundary_checks'].values()))
            results.append(item)
    ranked=sorted((r for r in results if r['recollapse']),
                  key=lambda r:(not r['pilot_eligible'],-r['peak_margin']))
    args.out_dir.mkdir(parents=True)
    for name,rows in [('scanned.jsonl',results),('candidates.jsonl',ranked)]:
        (args.out_dir/name).write_text(''.join(json.dumps(r)+'\n' for r in rows))
    with (args.out_dir/'trajectories.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=['id','layer','mean_margin','div_margin']);writer.writeheader()
        for r in results:
            for l,(m,d) in enumerate(zip(r['mean_margin'],r['div_margin']),1):
                writer.writerow(dict(id=r['id'],layer=l,mean_margin=m,div_margin=d))
    if ranked:
        (args.out_dir/'selected.json').write_text(json.dumps(ranked[0],indent=2)+'\n')
        draw(ranked[:args.top_k],args.out_dir/'candidate_trajectories.png')
    summary=dict(n_input=len(ids),n_scanned=len(results),n_recollapse=len(ranked),
        n_pilot_eligible=sum(r['pilot_eligible'] for r in ranked),pre_scan_exclusions=dict(reasons),
        candidate_check_failures={key:sum(not r[key] for r in ranked) for key in
            ('div_recollapse','immediate_divergence','bare_first_tokens_differ','a_div_matches_actual_first_a')},
        candidate_boundary_checks=dict(Counter(v for r in ranked for v in r['boundary_checks'].values())),
        selected_id=ranked[0]['id'] if ranked else None,
        min_peak_margin=args.min_peak_margin,model_source=source_name,revision=revision,
        token_convention_id=TOKEN_CONVENTION,
        convention='Answer-start gold tokens, NO added space; mean token LOGITS, not sequence likelihood. Final cached state already normalized.',
        selection='Baseline only; prioritize both-readout, immediate-divergence, actual-a-token-consistent recollapses, then largest mean peak.',
        caveat='If n_pilot_eligible=0, selected is descriptive only; do not automatically use for first-token suppression.',
        hashes={str(path):digest(path) for path in [run_path,response_path,cache,Path(__file__)]})
    (args.out_dir/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__': main()
