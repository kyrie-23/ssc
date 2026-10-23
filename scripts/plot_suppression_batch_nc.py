#!/usr/bin/env python3
"""Original NC suite on identical baseline/suppressed examples and token classes."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from answer_tokenization import TOKEN_CONVENTION
from compute_empirical_means import digest,validate_ids,load_records
from plot_cache_utils import label_layers

PANELS=[('nc1_cdnv','NC1 augmented CDNV (fourth-power denominator)'),
        ('vci','VCI'),('norms_var','Class-mean norm variance'),
        ('nc2_etf_error','NC2 ETF error'),('log_kern_var','Log-kernel variance'),
        ('nc3_dual_error','NC3 duality error'),('simcos_mean','NC3 mean cosine'),
        ('nc4_agree','NC4 classifier/NCC agreement'),('state_norm_mean','Mean hidden-state norm')]


def select_classes(tokens,threshold):
    labels,counts=np.unique(tokens,return_counts=True)
    retained=labels[counts>=threshold]
    keep=np.isin(tokens,retained)
    return keep,np.searchsorted(retained,tokens[keep]).astype(np.int64),retained


OUTCOME_GROUPS={'switched':'F_N','stayed_collapsed':'C','other':'O'}


def outcome_membership(batch_dir,ids,condition):
    """Join saved soft behavioral labels by ID, never by response-file order."""
    records=load_records(batch_dir/'responses.jsonl')
    if set(records)!=set(ids.tolist()):raise ValueError('Response/state IDs differ')
    labels=[]
    for sid in ids:
        record=records[sid]
        if record['baseline_group']!='C' or record['outcomes']['baseline']['post_group']!='C':
            raise ValueError('Outcome split requires verified baseline collapse')
        label=record['outcomes'][condition]['post_group']
        if label not in OUTCOME_GROUPS.values():raise ValueError(f'Unknown post group: {label}')
        labels.append(label)
    return np.array(labels)


def structural_metrics(h,y,baseline):
    """Auxiliary components and relational changes, not alternative NC definitions."""
    h=np.asarray(h,dtype=float);base=np.asarray(baseline,dtype=float)
    means=np.stack([h[y==k].mean(0) for k in range(int(y.max())+1)])
    within=np.array([((h[y==k]-means[k])**2).sum(1).mean() for k in range(len(means))])
    pair=np.maximum((means*means).sum(1)[:,None]+(means*means).sum(1)[None,:]-2*means@means.T,0)
    x=h-h.mean(0);b=base-base.mean(0);gram=x@x.T;gb=b@b.T
    distances=np.maximum(np.diag(gram)[:,None]+np.diag(gram)[None,:]-2*gram,0)
    db=np.maximum(np.diag(gb)[:,None]+np.diag(gb)[None,:]-2*gb,0)
    ratio=lambda n,d:float(n/d) if d>1e-12 else float('nan')
    gn,bn=np.linalg.norm(gram),np.linalg.norm(gb)
    return dict(within_class_variance_mean=float(within.mean()),
        between_class_squared_distance_mean=float(pair[np.triu_indices(len(means),1)].mean()),
        state_norm_mean=float(np.linalg.norm(h,axis=1).mean()),
        mean_shift_norm=float(np.linalg.norm(h.mean(0)-base.mean(0))),
        state_displacement_mean=float(np.linalg.norm(h-base,axis=1).mean()),
        centered_gram_relative_change=ratio(np.linalg.norm(gram-gb),bn),
        normalized_gram_change=float(np.linalg.norm(gram/gn-gb/bn)) if min(gn,bn)>1e-12 else float('nan'),
        pairwise_squared_distance_relative_change=ratio(np.linalg.norm(distances-db),np.linalg.norm(db)))


def render(real,nulls,out,target,n,k,cohort='baseline C recollapse cohort'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors=plt.get_cmap('tab10')
    conditions=list(real);layers=np.array([r['layer'] for r in real['baseline']])
    fig,axes=plt.subplots(3,3,figsize=(16,12))
    for ax,(key,title) in zip(axes.flat,PANELS):
        for index,condition in enumerate(conditions):
            values=np.array([r[key] for r in real[condition]])
            ax.plot(layers,values,color=colors(index%10),label=condition,
                    ls='--' if condition in ('s_plus','s_null') else '-')
            if condition=='baseline' or condition.startswith('D_lambda'):
                samples=np.array([[r[key] for r in rows] for rows in nulls[condition]])
                valid=np.isfinite(samples);count=valid.sum(0)
                avg=np.divide(np.where(valid,samples,0).sum(0),count,out=np.full(len(layers),np.nan),where=count>0)
                ax.plot(layers,avg,':',color=colors(index%10),alpha=.6)
        ax.set_title(title);label_layers(ax,layers);ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=7)
    fig.suptitle(f'{target}_div · {cohort} · N={n}, K={k}\n'
        'Identical examples/classes; means recomputed per condition. Dotted: baseline/D shuffled-label means.')
    fig.tight_layout(rect=(0,0,1,.94));fig.savefig(out/f'nc_{target}.png',dpi=150);plt.close(fig)
    keys=[('nc1_cdnv','NC1'),('nc2_etf_error','NC2 ETF error'),('simcos_mean','NC3 cosine'),('nc4_agree','NC4 agreement')]
    fig,axes=plt.subplots(4,2,figsize=(14,13))
    for row,(key,title) in enumerate(keys):
        baseline=np.array([r[key] for r in real['baseline']])
        for index,condition in enumerate(conditions):
            values=np.array([r[key] for r in real[condition]])
            for col,y in enumerate((values,values-baseline)):
                axes[row,col].plot(layers,y,label=condition,color=colors(index%10),ls='--' if condition in ('s_plus','s_null') else '-')
        for col in range(2):
            axes[row,col].set_title(title+(' · value' if col==0 else ' · difference from s-minus baseline'))
            label_layers(axes[row,col],layers);axes[row,col].grid(alpha=.2)
            if col:axes[row,col].axhline(0,color='black',lw=.5)
    axes[0,0].legend(fontsize=7);fig.tight_layout();fig.savefig(out/f'nc_{target}_changes.png',dpi=150);plt.close(fig)
    auxiliary=[('within_class_variance_mean','Mean within-class squared radius'),
        ('between_class_squared_distance_mean','Mean squared class separation'),
        ('mean_shift_norm','Shift of overall mean'),
        ('normalized_gram_change','Change in centered Gram shape (scale removed)'),
        ('pairwise_squared_distance_relative_change','Relative change in pairwise squared distances'),
        ('state_displacement_mean','Mean per-example displacement')]
    fig,axes=plt.subplots(2,3,figsize=(16,8))
    for ax,(key,title) in zip(axes.flat,auxiliary):
        for index,condition in enumerate(conditions):
            ax.plot(layers,[r[key] for r in real[condition]],label=condition,color=colors(index%10),
                    ls='--' if condition in ('s_plus','s_null') else '-')
        ax.set_title(title);label_layers(ax,layers);ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=7);fig.tight_layout();fig.savefig(out/f'geometry_{target}.png',dpi=150);plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--batch_dir',type=Path,required=True)
    p.add_argument('--source_run',type=Path,help='Optional untreated s-plus/s-null context references for the SAME IDs')
    p.add_argument('--min_per_class',type=int,default=2)
    p.add_argument('--n_shuffles',type=int,default=1)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--tile_size',type=int,default=1024)
    p.add_argument('--out_dir',type=Path,required=True)
    p.add_argument('--outcome_group',choices=OUTCOME_GROUPS,help='Exploratory subgroup defined by post-intervention soft behavior')
    p.add_argument('--outcome_condition',default='D_lambda_1',help='Condition defining the outcome subgroup; all curves use these SAME IDs')
    args=p.parse_args()
    if args.out_dir.exists() or args.min_per_class<2 or args.n_shuffles<1 or args.tile_size<1:
        p.error('New directory, min_per_class>=2 and positive shuffle/tile counts required')
    status=json.loads((args.batch_dir/'status.json').read_text())
    if status['status']!='COMPLETE' or status.get('token_convention_id')!=TOKEN_CONVENTION:raise ValueError('Need COMPLETE v2 batch')
    with np.load(args.batch_dir/'states.npz',allow_pickle=False) as z:
        ids=validate_ids(z['ids']);groups=z['groups'];tokens={s:z[s+'_div'] for s in ('a','b')}
        conditions={c:z['H_'+c] for c in status['conditions']}
    shape=conditions['baseline'].shape
    if shape[0]!=len(ids) or len(shape)!=3 or any(h.shape!=shape or not np.isfinite(h).all() for h in conditions.values()):raise ValueError('Batch dimensions/nonfinite states')
    if groups.shape!=(len(ids),) or np.any(groups!='C'):raise ValueError('This analysis expects the planned baseline collapse cohort')
    n_batch=len(ids)
    outcome_mask=None
    if args.outcome_group:
        if args.outcome_condition not in conditions:raise ValueError('Outcome condition absent from batch')
        labels=outcome_membership(args.batch_dir,ids,args.outcome_condition)
        outcome_mask=labels==OUTCOME_GROUPS[args.outcome_group]
    if args.source_run:
        plan=json.loads((args.batch_dir/'plan.json').read_text())
        if digest(args.source_run/'responses.jsonl') not in plan['hashes'].values():raise ValueError('Context source differs')
        for context in ('s_plus','s_null'):
            with np.load(args.source_run/'readouts'/f'{context}.npz',allow_pickle=False) as z:
                source_ids=validate_ids(z['ids']);lookup={sid:i for i,sid in enumerate(source_ids)}
                if not set(ids)<=set(source_ids):raise ValueError('Missing context IDs')
                conditions[context]=z['H_'+context][[lookup[sid] for sid in ids]]
            if conditions[context].shape!=shape or not np.isfinite(conditions[context]).all():raise ValueError('Invalid context cache')
    with np.load(args.batch_dir/'weights.npz',allow_pickle=False) as z:
        weight_tokens=z['token_ids'];weights=z['weights']
    if len(set(weight_tokens.tolist()))!=len(weight_tokens) or weights.shape!=(len(weight_tokens),shape[-1]):raise ValueError('Invalid weights')
    lookup={int(t):i for i,t in enumerate(weight_tokens)}
    if outcome_mask is not None:
        ids=ids[outcome_mask];tokens={s:t[outcome_mask] for s,t in tokens.items()}
        conditions={c:h[outcome_mask] for c,h in conditions.items()}
    args.out_dir.mkdir(parents=True)
    summary=dict(status='RUNNING',n_batch=n_batch,n_input=len(ids),baseline_groups={'C':len(ids)},targets={},
        conditions=list(conditions),min_per_class=args.min_per_class,n_shuffles=args.n_shuffles,
        class_policy='Fixed gold-token membership/threshold, same IDs across every condition; means recomputed per condition',
        behavioral_policy=('Exploratory post-treatment subgroup; paired condition changes within subgroup, NOT a causal comparison between outcome groups'
            if args.outcome_group else 'No post-treatment selection; baseline group C remains C even when output switches to b/other'),
        outcome_group=args.outcome_group,outcome_condition=args.outcome_condition if args.outcome_group else None,
        null='Same per-example label permutations reused across conditions and all layers, preserving class counts',
        nc1='Unmodified augmented CDNV with fourth-power denominator. Scale-confounded; auxiliary spread/distance/norm columns provided.',
        nc4='Original restricted output-head vs nearest-condition-class-mean agreement; in-cohort, not held-out accuracy',
        limitations='Construction review deferred. Aggregate shuffled means are not significance tests. a/b cohorts may differ.',
        post_groups=status['post_groups'],
        hashes={str(q):digest(q) for q in [args.batch_dir/'states.npz',args.batch_dir/'weights.npz',
            args.batch_dir/'status.json',Path(__file__),Path(__file__).with_name('get_nc.py')]})
    if args.outcome_group:
        summary['hashes'][str(args.batch_dir/'responses.jsonl')]=digest(args.batch_dir/'responses.jsonl')
    def save(): (args.out_dir/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    save()
    try:
        for side in ('a','b'):
            keep,y,retained=select_classes(tokens[side],args.min_per_class)
            info=dict(n_examples=int(keep.sum()),n_classes=len(retained),token_ids=retained.tolist(),ids=ids[keep].tolist())
            summary['targets'][side]=info
            if len(retained)<2:info['status']='not_estimable_fewer_than_two_classes';save();continue
            from get_nc import _run_nc_per_layer
            W=torch.from_numpy(np.stack([weights[lookup[int(t)]] for t in retained])).float()
            perms=[np.random.default_rng(args.seed+i).permutation(y) for i in range(args.n_shuffles)]
            np.savez(args.out_dir/f'cohort_{side}.npz',ids=ids[keep],labels=y,shuffled=np.stack(perms),token_ids=retained)
            real={};nulls={};all_rows=[]
            for condition,h in conditions.items():
                print(f'{side}: {condition}, N={keep.sum()}, K={len(retained)}',flush=True)
                current=h[keep,1:];base=conditions['baseline'][keep,1:]
                def calculate(labels):
                    output=_run_nc_per_layer(current,labels,W,max(args.tile_size,len(retained)),'log')
                    for layer,row in enumerate(output):row.update(layer=layer+1,**structural_metrics(current[:,layer],labels,base[:,layer]))
                    return output
                real[condition]=calculate(y);nulls[condition]=[calculate(labels) for labels in perms]
                for kind,shuffle,rows in [('real',-1,real[condition])]+[('shuffled',i,rows) for i,rows in enumerate(nulls[condition])]:
                    all_rows.extend(dict(target=side,condition=condition,label_condition=kind,shuffle_index=shuffle,**r) for r in rows)
                with (args.out_dir/f'nc_{side}.csv').open('w') as f:
                    writer=csv.DictWriter(f,fieldnames=all_rows[0].keys());writer.writeheader();writer.writerows(all_rows)
            render(real,nulls,args.out_dir,side,int(keep.sum()),len(retained),
                cohort=f'baseline C → {args.outcome_group} under {args.outcome_condition}' if args.outcome_group else 'baseline C recollapse cohort')
            info['status']='complete';save()
        summary['status']='COMPLETE';save()
    except Exception as exc:summary.update(status='FAILED',error=str(exc));save();raise
    print(json.dumps(summary['targets'],indent=2))


if __name__=='__main__':main()
