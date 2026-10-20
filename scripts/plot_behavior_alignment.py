#!/usr/bin/env python3
"""Cosine to fixed empirical a/b prototypes, split by new behavioral labels."""
import argparse
from answer_tokenization import require_current_convention, TOKEN_CONVENTION
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from compute_empirical_means import digest, get_mean, load_records
from plot_cache_utils import CONTEXTS, finite_stats, label_layers, load_pool, load_readouts


def cosine(h, target):
    denominator = np.linalg.norm(h, axis=-1)*np.linalg.norm(target, axis=-1)
    return np.divide(np.sum(h*target, axis=-1), denominator,
                     out=np.full(denominator.shape, np.nan), where=denominator>0)


def score_alignment(ids, states, pools, *, centering='none'):
    baseline = states['s_minus']
    n, layers, _ = baseline.shape
    scores = np.full((n,3,3,layers), np.nan)
    counts = np.zeros((n,2), dtype=int)
    members = (pools[0]['class_index'] >= 0) & (pools[1]['class_index'] >= 0)
    total = baseline[members].sum(axis=0, dtype=np.float64)
    for i,sid in enumerate(ids):
        center = 0
        if centering == 'reference':
            remaining = int(members.sum()) - int(members[i])
            if remaining < 1:
                continue
            center = (total - (baseline[i] if members[i] else 0))/remaining
        targets = []
        for side,pool in enumerate(pools):
            cls = pool['class_index'][i]
            if cls < 0:
                targets.append(None)
                continue
            label = pool['class_labels'][cls]
            mean,count = get_mean(pool,label,exclude_id=sid,exclude_state=baseline[i])
            counts[i,side] = count
            targets.append(mean)
        for s,context in enumerate(CONTEXTS):
            h = states[context][i].astype(np.float64)-center
            for side,target in enumerate(targets):
                if target is not None:
                    scores[i,s,side] = cosine(h,target-center)
            scores[i,s,2] = scores[i,s,1]-scores[i,s,0]
    # Embedding-stage entry may have zero centered norm; do not require it.
    matched = np.isfinite(scores[:,:,:2,1:]).all(axis=(1,2,3))
    return scores, counts, matched


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run_dir',type=Path,required=True)
    p.add_argument('--means_dir',type=Path,help='Defaults to run_dir/means_sminus')
    p.add_argument('--audit',type=Path,help='Defaults to run_dir/cleaning/audited.jsonl')
    p.add_argument('--definition',choices=('token','answer'),default='token')
    p.add_argument('--rule',choices=('soft','token'),default='soft')
    p.add_argument('--min_per_class',type=int,default=2,
                   help='Minimum remaining references after LOO (default: 2, overrides saved eligibility threshold)')
    p.add_argument('--centering',choices=('none','reference'),default='none')
    p.add_argument('--out_dir',type=Path,required=True)
    args=p.parse_args()
    if args.out_dir.exists() or args.min_per_class<1:
        p.error('Use a new output directory and a positive threshold')
    means_dir=args.means_dir or args.run_dir/'means_sminus'
    audit_path=args.audit or args.run_dir/'cleaning/audited.jsonl'
    metadata=json.loads((means_dir/'metadata.json').read_text())
    if args.definition=='token': require_current_convention(metadata)
    baseline_path=args.run_dir/'readouts/s_minus.npz'
    if metadata['state']!='s_minus' or digest(baseline_path) not in metadata['inputs'].values():
        raise ValueError('References must come from this exact baseline s-minus cache')
    ids,states=load_readouts(args.run_dir)
    if states['s_minus'].shape[1]<2:
        raise ValueError('At least one transformer state is required')
    paths=[means_dir/f'{args.definition}_{side}.npz' for side in ('a','b')]
    pools=[load_pool(path,ids,statistics=True) for path in paths]
    saved_thresholds=[int(pool['min_per_class']) for pool in pools]
    for pool in pools:
        pool['min_per_class']=np.array(args.min_per_class)
    records=load_records(audit_path)
    if args.rule=='token' and any(r['cleaning']['labels'].get('token_convention_id')!=TOKEN_CONVENTION for r in records.values()):
        raise ValueError('Legacy token behavior labels: rerun audit_cleaning.py in a new directory')
    if set(ids)!=set(records):
        raise ValueError('Audit and cache ID coverage differ')
    labels=np.array([records[sid]['cleaning']['labels']['group_'+args.rule] for sid in ids])
    eligible=np.array([records[sid]['cleaning']['eligible'][args.rule] for sid in ids],dtype=bool)
    scores,counts,matched=score_alignment(ids,states,pools,centering=args.centering)
    coverage={}
    rows=[]
    for group in ('F_N','C','O'):
        group_mask=labels==group
        keep=group_mask & eligible & matched
        coverage[group]=dict(labeled=int(group_mask.sum()),eligible_behavior=int((group_mask&eligible).sum()),
                             both_references_available=int((group_mask&eligible&(counts>=np.array([p['min_per_class'] for p in pools])).all(1)).sum()),
                             plotted=int(keep.sum()),ids=ids[keep].tolist())
        for s,context in enumerate(CONTEXTS):
            for metric,name in enumerate(('cosine_a','cosine_b','gap_b_minus_a')):
                for layer in range(scores.shape[-1]):
                    rows.append(dict(group=group,context=context,metric=name,layer=layer,
                                     **finite_stats(scores[keep,s,metric,layer])))
    args.out_dir.mkdir(parents=True)
    np.savez_compressed(args.out_dir/'per_example.npz',ids=ids,groups=labels,eligible=eligible,
                        matched=matched,alignment=scores,remaining_counts=counts)
    with (args.out_dir/'per_layer.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)
    fig,axes=plt.subplots(2,6,figsize=(23,8),sharex=True,squeeze=False)
    x=np.arange(1,scores.shape[-1])
    for row,group in enumerate(('F_N','C')):
        keep=(labels==group)&eligible&matched
        for s,context in enumerate(CONTEXTS):
            for metric in range(3):
                ax=axes[row,2*s+(metric==2)]
                values=scores[keep,s,metric,1:]
                if len(values):
                    mean=values.mean(0)
                    ax.plot(x,mean,label=('a','b','b − a')[metric],color=('#2864B4','#D87516','#555555')[metric])
                    if len(values)>1:
                        sem=values.std(0,ddof=1)/np.sqrt(len(values))
                        ax.fill_between(x,mean-sem,mean+sem,alpha=.12,color=('#2864B4','#D87516','#555555')[metric])
            for k in (0,1):
                ax=axes[row,2*s+k]
                ax.set_title(f'{group} · {context} · n={keep.sum()}\n'+('a and b alignment' if k==0 else 'b − a gap'))
                ax.axhline(0,color='black',lw=.5); ax.grid(alpha=.2)
                label_layers(ax,x)
                if keep.any(): ax.legend()
                else: ax.text(.5,.5,'No matched eligible examples',ha='center',transform=ax.transAxes)
    # Share scales across behavior groups and contexts for comparable panels.
    for columns in ((0,2,4),(1,3,5)):
        chosen=[axes[r,c] for r in range(2) for c in columns]
        low=min(ax.get_ylim()[0] for ax in chosen); high=max(ax.get_ylim()[1] for ax in chosen)
        for ax in chosen: ax.set_ylim(low,high)
    fig.suptitle(f'Empirical-prototype cosine · {args.definition} classes · {args.rule} behavior labels\n'
                 f'Centering: {args.centering}; fixed baseline s− references, leave-one-out; bands ±1 SEM')
    fig.tight_layout(rect=(0,0,1,.93)); fig.savefig(args.out_dir/'alignment.png',dpi=160); plt.close(fig)
    report=dict(coverage=coverage,definition=args.definition,rule=args.rule,centering=args.centering,
                min_remaining=[int(pool['min_per_class']) for pool in pools],
                saved_artifact_thresholds=saved_thresholds,
                metric='Cosine to empirical hidden-state means; not raw token vectors or NC4',
                cohort='Both targets finite at all plotted layers/contexts; same examples for both targets and gaps',
                references='Separate gold-a/gold-b label pools from unfiltered baseline s-minus states',
                uncertainty='±1 SEM across examples; not a confidence interval or independent-fact bootstrap',
                hashes={str(path):digest(path) for path in [audit_path,means_dir/'metadata.json',*paths,
                    *[args.run_dir/'readouts'/(context+'.npz') for context in CONTEXTS]]})
    (args.out_dir/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    from plot_layer_diagnostics import render
    render(args.out_dir/'per_example.npz',args.out_dir/'layer_diagnostics',report)
    print(json.dumps(coverage,indent=2))


if __name__=='__main__': main()
