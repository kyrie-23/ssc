#!/usr/bin/env python3
"""CPU-only fixed-prototype comparison from a completed suppression state cache."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from answer_tokenization import require_current_convention
from compute_empirical_means import digest, get_mean, validate_ids
from plot_cache_utils import label_layers, load_pool


def cos(x,y):
    denom=np.linalg.norm(x,axis=-1)*np.linalg.norm(y,axis=-1)
    return np.divide((x*y).sum(-1),denom,out=np.full(denom.shape,np.nan),where=denom>1e-10)


def score_conditions(states,prototypes,center,direction=None):
    """All conditions use the same layerwise center and query-excluded means."""
    direction=None if direction is None else np.asarray(direction,dtype=float)
    if direction is not None:
        if not np.isfinite(direction).all() or np.linalg.norm(direction)<1e-10:raise ValueError('Invalid D')
        direction=direction/np.linalg.norm(direction)
    result={}
    for label,h in states.items():
        q=np.asarray(h,dtype=float)[1:]-center[1:]
        values={}
        for side,mean in prototypes.items():
            if mean is None:continue
            target=mean[1:]-center[1:]
            values[side]=cos(q,target)
            if direction is not None:
                perpendicular=lambda x:x-(x@direction)[:,None]*direction
                values[side+'_perp']=cos(perpendicular(q),perpendicular(target))
        result[label]=values
    return result


def analyze(run_dir,suppression_dir,means_dir,out_dir,min_remaining=2,direction=None):
    run_dir,suppression_dir,means_dir,out_dir=map(Path,(run_dir,suppression_dir,means_dir,out_dir))
    if out_dir.exists():raise ValueError('Use a new output directory')
    status=json.loads((suppression_dir/'status.json').read_text())
    if status['status']!='COMPLETE':raise ValueError('Suppression run must be COMPLETE')
    sid=status['example_id']
    meta_path=means_dir/'metadata.json';metadata=json.loads(meta_path.read_text());require_current_convention(metadata)
    source=run_dir/'readouts/s_minus.npz'
    if metadata['state']!='s_minus' or digest(source) not in metadata['inputs'].values():
        raise ValueError('Prototype bank does not match baseline cache')
    # Completed suppression status includes the source response hash.
    if digest(run_dir/'responses.jsonl') not in status['hashes'].values():
        raise ValueError('Suppression source responses differ from this collection')
    with np.load(source,allow_pickle=False) as z:
        ids=validate_ids(z['ids']);h=z['H_s_minus']
    found=np.flatnonzero(ids==sid)
    if len(found)!=1:raise ValueError('Missing query ID')
    i=int(found[0]);original=h[i]
    pools={side:load_pool(means_dir/f'token_{side}.npz',ids,statistics=True) for side in ('a','b')}
    members=np.logical_and.reduce([p['class_index']>=0 for p in pools.values()])
    n=int(members.sum())-int(members[i])
    if n<1:raise ValueError('No reference examples after query exclusion')
    center=(h[members].sum(0,dtype=float)-(original if members[i] else 0))/n
    prototypes={};counts={};tokens={}
    for side,pool in pools.items():
        pool['min_per_class']=np.array(min_remaining)
        c=int(pool['class_index'][i])
        if c<0:raise ValueError('Query has no valid divergent-token class')
        token=str(pool['class_labels'][c]);tokens[side]=int(token)
        prototypes[side],counts[side]=get_mean(pool,token,exclude_id=sid,exclude_state=original)
    with np.load(suppression_dir/'states.npz',allow_pickle=False) as z:
        states={key:z[key] for key in z.files}
    if 'baseline' not in states or any(v.shape!=original.shape or not np.isfinite(v).all() for v in states.values()):
        raise ValueError('Invalid or mismatched suppression state arrays')
    scores=score_conditions(states,prototypes,center,direction)
    report=dict(example_id=sid,tokens=tokens,remaining_class_counts=counts,min_remaining=min_remaining,
        prototype_status={s:'available' if mu is not None else 'insufficient_references' for s,mu in prototypes.items()},
        center_reference_count=n,center_policy='Fixed baseline intersection reference mean, query excluded',
        prototype_policy='Separate fixed gold-a/gold-b baseline s-minus token pools; original cached query excluded',
        output='Single-example cosine to empirical prototypes, NOT aggregate NC3 or semantic full-answer prototypes',
        direction_removed=direction is not None,window=status['window'],
        baseline_rerun_vs_cached_max_abs=float(np.max(np.abs(states['baseline'].astype(float)-original))),
        hashes={str(p):digest(p) for p in [source,meta_path,suppression_dir/'states.npz',
            suppression_dir/'status.json',means_dir/'token_a.npz',means_dir/'token_b.npz',Path(__file__)]})
    out_dir.mkdir(parents=True)
    (out_dir/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    if all(mu is None for mu in prototypes.values()):return report
    rows=[]
    for label,values in scores.items():
        for key,y in values.items():
            delta=y-scores['baseline'][key]
            for l,(value,change) in enumerate(zip(y,delta),1):
                rows.append(dict(condition=label,target=key,layer=l,cosine=float(value),delta_from_baseline=float(change)))
    with (out_dir/'alignment.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
    saved=dict(center=center,**{f'prototype_{s}':v for s,v in prototypes.items() if v is not None})
    if direction is not None:saved['direction']=direction
    np.savez_compressed(out_dir/'fixed_references.npz',**saved)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    keys=list(scores['baseline'])
    fig,axes=plt.subplots(len(keys),2,figsize=(14,3.3*len(keys)),squeeze=False)
    for row,key in enumerate(keys):
        for label,values in scores.items():
            y=values[key];x=np.arange(1,len(y)+1)
            for col,v in enumerate((y,y-scores['baseline'][key])):
                axes[row,col].plot(x,v,label=label,ls=':' if label.startswith('random') else '-')
        for col in range(2):
            ax=axes[row,col];label_layers(ax,x);ax.grid(alpha=.2);ax.axhline(0,color='black',lw=.5)
            ax.axvspan(status['window'][0]-.5,status['window'][-1]+.5,color='gray',alpha=.06)
            ax.set_title(f'{key} · '+('cosine to fixed prototype' if col==0 else 'change from untreated baseline'))
    axes[0,0].legend(fontsize=8)
    fig.suptitle(f'{sid} · fixed empirical token prototypes · query excluded · reference centered\n'
                 f'Remaining references: a={counts["a"]}, b={counts["b"]}; no uncertainty bands for this single query')
    fig.tight_layout(rect=(0,0,1,.95));fig.savefig(out_dir/'prototype_alignment.png',dpi=150);plt.close(fig)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('run_dir','suppression_dir','means_dir','out_dir'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--min_per_class',type=int,default=2,help='Remaining references after LOO')
    source=p.add_mutually_exclusive_group()
    source.add_argument('--model_name',help='Matching head shard for optional D-perpendicular diagnostic; no model loaded')
    source.add_argument('--model_dir',type=Path)
    args=p.parse_args()
    if args.min_per_class<1:p.error('Positive remaining count required')
    direction=None
    if args.model_name or args.model_dir:
        from plot_cached_nc import resolve_checkpoint
        from find_recollapse_examples import read_weight
        status=json.loads((args.suppression_dir/'status.json').read_text())
        sid=status['example_id']
        # Memberships are generated under the corrected token convention.
        require_current_convention(json.loads((args.means_dir/'metadata.json').read_text()))
        tokens=[]
        for side in ('a','b'):
            with np.load(args.means_dir/f'token_{side}.npz',allow_pickle=False) as z:
                rows=np.flatnonzero(z['ids']==sid)
                if len(rows)!=1 or z['class_index'][rows[0]]<0:raise ValueError('Missing query token membership')
                tokens.append(int(z['class_labels'][z['class_index'][rows[0]]]))
        folder=resolve_checkpoint(args.model_dir,args.model_name,status.get('revision'))
        weights=read_weight(folder,'lm_head.weight',tokens).numpy()
        direction=weights[1]-weights[0]
    report=analyze(args.run_dir,args.suppression_dir,args.means_dir,args.out_dir,args.min_per_class,direction)
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
