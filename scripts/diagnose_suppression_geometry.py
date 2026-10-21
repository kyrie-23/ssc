#!/usr/bin/env python3
"""Explore saved suppression geometry using fixed reference distributions (CPU)."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from answer_tokenization import require_current_convention
from compute_empirical_means import digest, validate_ids
from plot_cache_utils import label_layers


def unit(x):
    norms=np.linalg.norm(x,axis=-1,keepdims=True)
    return np.divide(x,norms,out=np.zeros_like(x,dtype=float),where=norms>1e-12)


def nearest_metrics(query,means,target_index):
    """Fixed raw Euclidean prototypes, one layer. No query included in bank."""
    distances=np.maximum((query*query).sum(-1)[:,None]+(means*means).sum(-1)[None,:]-2*query@means.T,0)
    target=distances[:,target_index]
    return distances.argmin(1),1+(distances<target[:,None]).sum(1)


def geometry_values(h,baseline,center,prototype,references,direction):
    delta=h-baseline;q=h-center;qb=baseline-center;m=prototype-center
    spread=np.sqrt(((references-prototype)**2).sum(-1).mean(0))
    parallel=delta@direction;perp=delta-parallel[:,None]*direction
    ratio=lambda x,y:np.divide(x,y,out=np.full_like(x,np.nan,dtype=float),where=y>1e-12)
    return dict(centered_cosine=(unit(q)*unit(m)).sum(-1),
        cosine_to_baseline=(unit(q)*unit(qb)).sum(-1),
        raw_state_norm=np.linalg.norm(h,axis=-1),centered_state_norm=np.linalg.norm(q,axis=-1),
        distance_to_prototype=np.linalg.norm(h-prototype,axis=-1),
        distance_over_class_rms=ratio(np.linalg.norm(h-prototype,axis=-1),spread),
        displacement_over_class_rms=ratio(np.linalg.norm(delta,axis=-1),spread),
        displacement_over_centered_norm=ratio(np.linalg.norm(delta,axis=-1),np.linalg.norm(qb,axis=-1)),
        perpendicular_displacement_over_class_rms=ratio(np.linalg.norm(perp,axis=-1),spread),
        class_rms_radius=spread,delta_parallel=parallel)


def bootstrap_cosine_changes(states,center,references,direction,repeats,seed,chunk=10):
    """Paired draws across conditions; fixed center/D. Not query-population uncertainty."""
    labels=list(states);q=np.stack([states[k]-center for k in labels]);base=labels.index('baseline')
    dq=unit(q)-unit(q)[base]
    perp=lambda x:x-(x@direction)[...,None]*direction
    dqp=unit(perp(q))-unit(perp(q))[base]
    rng=np.random.default_rng(seed);n=len(references);full=[];outside=[]
    for start in range(0,repeats,chunk):
        size=min(chunk,repeats-start)
        counts=rng.multinomial(n,np.full(n,1/n),size=size)
        means=(counts@references.reshape(n,-1)/n).reshape(size,*references.shape[1:])-center
        full.append(np.einsum('cld,bld->cbl',dq,unit(means)))
        outside.append(np.einsum('cld,bld->cbl',dqp,unit(perp(means))))
    return labels,{key:np.concatenate(value,axis=1) for key,value in [('full',full),('perp',outside)]}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('run_dir','suppression_dir','means_dir','prototype_dir','out_dir'):
        p.add_argument('--'+arg,type=Path,required=True)
    p.add_argument('--min_per_class',type=int,default=2,help='References after excluding query')
    p.add_argument('--bootstrap',type=int,default=100,help='Reference-mean bootstrap draws, not additional model examples')
    p.add_argument('--seed',type=int,default=42)
    args=p.parse_args()
    if args.out_dir.exists() or args.min_per_class<2 or args.bootstrap<20:
        p.error('New output directory, min_per_class>=2, bootstrap>=20 required')
    status=json.loads((args.suppression_dir/'status.json').read_text())
    if status['status']!='COMPLETE':raise ValueError('Suppression run not COMPLETE')
    meta=json.loads((args.means_dir/'metadata.json').read_text());require_current_convention(meta)
    cache=args.run_dir/'readouts/s_minus.npz'
    cache_hash=digest(cache)
    if meta['state']!='s_minus' or cache_hash not in meta['inputs'].values():raise ValueError('Reference cache mismatch')
    previous=json.loads((args.prototype_dir/'summary.json').read_text())
    if previous['example_id']!=status['example_id'] or cache_hash not in previous['hashes'].values():raise ValueError('Prototype analysis mismatch')
    if digest(args.suppression_dir/'states.npz') not in previous['hashes'].values():raise ValueError('Intervention states changed')
    for side in ('a','b'):
        if digest(args.means_dir/f'token_{side}.npz') not in previous['hashes'].values():raise ValueError('Prototype bank changed')
    with np.load(args.prototype_dir/'fixed_references.npz',allow_pickle=False) as z:
        if 'direction' not in z:raise ValueError('Recompute prototype plot with --model_name or --model_dir to save D')
        center=z['center'][1:];d=z['direction'];d=d/np.linalg.norm(d)
        prototypes={side:z[f'prototype_{side}'][1:] for side in ('a','b') if f'prototype_{side}' in z}
    with np.load(cache,allow_pickle=False) as z:
        ids=validate_ids(z['ids']);h=z['H_s_minus']
    query=np.flatnonzero(ids==status['example_id'])
    if len(query)!=1:raise ValueError('Missing query')
    qi=int(query[0])
    with np.load(args.suppression_dir/'states.npz',allow_pickle=False) as z:
        states={key:z[key][1:].astype(float) for key in z.files}
    baseline=states['baseline'];rows=[];bands=[];coverage={}
    args.out_dir.mkdir(parents=True)
    for side,prototype in prototypes.items():
        print(f'{side}: loading fixed class bank',flush=True)
        with np.load(args.means_dir/f'token_{side}.npz',allow_pickle=False) as z:
            if not np.array_equal(z['ids'],ids):raise ValueError('Reference ID order mismatch')
            membership=z['class_index'];counts=z['counts'].copy();tokens=z['class_labels'];sums=z['sums'][:,1:]
        target=int(membership[qi])
        if target<0:raise ValueError('Missing target class')
        sums[target]-=h[qi,1:];counts[target]-=1
        eligible=np.flatnonzero(counts>=args.min_per_class)
        if target not in eligible:
            coverage[side]=dict(status='insufficient_references',remaining=int(counts[target]));continue
        # Only one role's bank is held in memory. Reuse sums storage for means.
        np.divide(sums,counts[:,None,None],out=sums,where=counts[:,None,None]>0)
        bank=sums[eligible];target_index=int(np.flatnonzero(eligible==target)[0])
        reference_indices=np.flatnonzero((membership==target)&(np.arange(len(ids))!=qi))
        refs=h[reference_indices,1:].astype(float)
        if not np.allclose(bank[target_index],prototype,rtol=1e-6,atol=1e-6):raise ValueError('Saved prototype disagrees with excluded query mean')
        coverage[side]=dict(status='complete',remaining=len(refs),retained_classes=len(eligible),token=int(tokens[target]))
        role_rows={}
        for label,value in states.items():role_rows[label]=geometry_values(value,baseline,center,prototype,refs,d)
        print(f'{side}: nearest-class ranks over {len(eligible)} classes; {len(refs)} target references',flush=True)
        labels=list(states)
        for layer in range(len(baseline)):
            pred,rank=nearest_metrics(np.stack([states[k][layer] for k in labels]),bank[:,layer],target_index)
            baseline_pred=pred[labels.index('baseline')]
            for ci,label in enumerate(labels):
                rows.append(dict(condition=label,target=side,layer=layer+1,
                    **{k:float(v[layer]) for k,v in role_rows[label].items()},
                    nearest_token=int(tokens[eligible[pred[ci]]]),target_token_rank=int(rank[ci]),
                    nearest_decision_preserved=bool(pred[ci]==baseline_pred)))
        del bank,sums
        print(f'{side}: {args.bootstrap} paired reference bootstrap draws',flush=True)
        labels,draws=bootstrap_cosine_changes(states,center,refs,d,args.bootstrap,args.seed)
        for space,values in draws.items():
            low,median,high=np.quantile(values,[.025,.5,.975],axis=1)
            for ci,label in enumerate(labels):
                for layer in range(len(baseline)):
                    bands.append(dict(condition=label,target=side,space=space,layer=layer+1,
                        low=float(low[ci,layer]),median=float(median[ci,layer]),high=float(high[ci,layer])))
    for name,data in [('geometry.csv',rows),('prototype_bootstrap.csv',bands)]:
        if not data:continue
        with (args.out_dir/name).open('w') as f:
            writer=csv.DictWriter(f,fieldnames=data[0].keys());writer.writeheader();writer.writerows(data)
    summary=dict(example_id=status['example_id'],coverage=coverage,bootstrap=args.bootstrap,seed=args.seed,
        interpretation='Exploratory single-query diagnostics. No aggregate NC1/NC3/NC4 or preservation-equivalence claim.',
        uncertainty='95% percentile reference-bootstrap intervals for paired cosine changes; center/D/states fixed. '
                    'Not uncertainty across intervention examples; no multiple-comparison correction.',
        nearest='Fixed raw Euclidean class means, query excluded; class counts filtered identically for every condition.',
        scale='Displacement divided by RMS radius of the fixed target reference class, not an NC1 estimate.',
        final_state='Last output includes final normalization.',
        hashes={str(q):digest(q) for q in [args.suppression_dir/'states.npz',args.means_dir/'metadata.json',
            args.prototype_dir/'fixed_references.npz',Path(__file__)]})
    (args.out_dir/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    if rows:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fields=['displacement_over_class_rms','perpendicular_displacement_over_class_rms',
                'distance_over_class_rms','target_token_rank']
        sides=[s for s,c in coverage.items() if c['status']=='complete']
        fig,axes=plt.subplots(len(fields),len(sides),figsize=(7*len(sides),12),squeeze=False)
        for j,side in enumerate(sides):
            for i,key in enumerate(fields):
                ax=axes[i,j]
                for label in states:
                    selected=[r for r in rows if r['target']==side and r['condition']==label]
                    ax.plot([r['layer'] for r in selected],[r[key] for r in selected],label=label,ls=':' if label.startswith('random') else '-')
                label_layers(ax,np.arange(1,len(baseline)+1));ax.set_title(f'{side}: {key}');ax.grid(alpha=.2)
        axes[0,0].legend(fontsize=8);fig.tight_layout();fig.savefig(args.out_dir/'geometry_diagnostics.png',dpi=150);plt.close(fig)
        fig,axes=plt.subplots(len(sides),2,figsize=(14,3.5*len(sides)),squeeze=False)
        for i,side in enumerate(sides):
            for j,space in enumerate(('full','perp')):
                ax=axes[i,j]
                for label in states:
                    if label=='baseline':continue
                    data=[r for r in bands if r['target']==side and r['space']==space and r['condition']==label]
                    x=[r['layer'] for r in data];ax.plot(x,[r['median'] for r in data],label=label)
                    if label.startswith('D_lambda'):ax.fill_between(x,[r['low'] for r in data],[r['high'] for r in data],alpha=.15)
                ax.axhline(0,color='black',lw=.6);label_layers(ax,np.arange(1,len(baseline)+1));ax.grid(alpha=.2)
                ax.set_title(f'{side}: {space} cosine change · reference-bootstrap uncertainty')
        axes[0,0].legend(fontsize=8);fig.tight_layout();fig.savefig(args.out_dir/'prototype_uncertainty.png',dpi=150);plt.close(fig)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
