#!/usr/bin/env python3
"""Explore paired NC changes grouped by saved post-suppression behavior (CPU only)."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from answer_tokenization import TOKEN_CONVENTION
from compute_empirical_means import digest,validate_ids
from plot_suppression_batch_nc import OUTCOME_GROUPS,outcome_membership,select_classes
from plot_cache_utils import label_layers


def coverage_report(ids,tokens,labels,threshold):
    report={}
    for name,label in OUTCOME_GROUPS.items():
        mask=labels==label
        targets={}
        for side,values in tokens.items():
            raw,counts=np.unique(values[mask],return_counts=True)
            keep,_,retained=select_classes(values[mask],threshold)
            targets[side]=dict(n_examples=int(keep.sum()),n_classes=len(retained),
                token_counts={str(int(t)):int(n) for t,n in zip(raw,counts)},
                token_ids=retained.tolist(),estimable=len(retained)>=2)
        report[name]=dict(n_raw=int(mask.sum()),ids=ids[mask].tolist(),targets=targets)
    return report


def render_changes(out_dir,condition,report):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for side in ('a','b'):
        fig,axes=plt.subplots(2,2,figsize=(13,8));plotted=False
        for group,info in report.items():
            path=out_dir/group/f'nc_{side}.csv'
            if not path.exists():continue
            with path.open() as f:rows=[r for r in csv.DictReader(f) if r['label_condition']=='real']
            baseline={int(r['layer']):r for r in rows if r['condition']=='baseline'}
            treated=sorted((r for r in rows if r['condition']==condition),key=lambda r:int(r['layer']))
            layers=np.array([int(r['layer']) for r in treated])
            target=info['targets'][side]
            for ax,(key,title) in zip(axes.flat,[('nc1_cdnv','NC1 CDNV'),('nc2_etf_error','NC2 ETF error'),
                    ('simcos_mean','NC3 mean cosine'),('nc4_agree','NC4 agreement')]):
                delta=[float(r[key])-float(baseline[int(r['layer'])][key]) for r in treated]
                ax.plot(layers,delta,label=f'{group}: N={target["n_examples"]}, K={target["n_classes"]}')
                ax.set_title(title+' · treated − baseline');label_layers(ax,layers)
            plotted=True
        if plotted:
            for ax in axes.flat:ax.axhline(0,color='black',lw=.5);ax.grid(alpha=.2)
            axes[0,0].legend(fontsize=8)
            fig.suptitle(f'{side}_div · paired changes under {condition}, grouped by subsequent answer\n'
                'Exploratory outcome groups; token-class composition can differ. No uncertainty bands.')
            fig.tight_layout(rect=(0,0,1,.91));fig.savefig(out_dir/f'outcome_changes_{side}.png',dpi=150)
        plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--batch_dir',type=Path,required=True)
    p.add_argument('--condition',default='D_lambda_1')
    p.add_argument('--min_per_class',type=int,default=2)
    p.add_argument('--n_shuffles',type=int,default=1)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--coverage_only',action='store_true',help='Report counts without loading hidden states or running NC')
    p.add_argument('--out_dir',type=Path,required=True)
    args=p.parse_args()
    if args.out_dir.exists() or args.min_per_class<2 or args.n_shuffles<1:
        p.error('Use a new directory, min_per_class>=2, and positive n_shuffles')
    status=json.loads((args.batch_dir/'status.json').read_text())
    if status['status']!='COMPLETE' or status.get('token_convention_id')!=TOKEN_CONVENTION:
        raise ValueError('Need COMPLETE v2 batch')
    if args.condition=='baseline' or args.condition not in status['conditions']:
        raise ValueError('Choose a captured intervention condition, not baseline')
    with np.load(args.batch_dir/'states.npz',allow_pickle=False) as z:
        ids=validate_ids(z['ids']);groups=z['groups'];tokens={s:z[s+'_div'] for s in ('a','b')}
    if groups.shape!=ids.shape or np.any(groups!='C') or any(t.shape!=ids.shape for t in tokens.values()):
        raise ValueError('Expected aligned baseline collapse IDs and tokens')
    labels=outcome_membership(args.batch_dir,ids,args.condition)
    coverage=coverage_report(ids,tokens,labels,args.min_per_class)
    print(json.dumps(coverage,indent=2),flush=True)
    args.out_dir.mkdir(parents=True)
    summary=dict(status='COVERAGE_ONLY' if args.coverage_only else 'RUNNING',condition=args.condition,
        n_batch=len(ids),min_per_class=args.min_per_class,coverage=coverage,
        limitations='Post-treatment descriptive groups, not causal subgroup effects. Separate class filters can change token composition. '
            'Small class means and in-cohort NC4 are unstable; no uncertainty intervals. Soft labels are substring based. '
            'All examples, including O, are reported; no successful-response selection in the parent aggregate analysis.',
        hashes={str(q):digest(q) for q in [args.batch_dir/'responses.jsonl',args.batch_dir/'status.json',Path(__file__)]})
    def save():(args.out_dir/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    save()
    if args.coverage_only:return
    try:
        for name,info in coverage.items():
            if not any(t['estimable'] for t in info['targets'].values()):
                info['status']='not_estimable_fewer_than_two_classes';save();continue
            subprocess.run([sys.executable,str(Path(__file__).with_name('plot_suppression_batch_nc.py')),
                '--batch_dir',str(args.batch_dir),'--outcome_group',name,'--outcome_condition',args.condition,
                '--min_per_class',str(args.min_per_class),'--n_shuffles',str(args.n_shuffles),'--seed',str(args.seed),
                '--out_dir',str(args.out_dir/name)],check=True)
            info['status']='complete';save()
        render_changes(args.out_dir,args.condition,coverage)
        summary['status']='COMPLETE';save()
    except Exception as exc:
        summary.update(status='FAILED',error=str(exc));save();raise


if __name__=='__main__':main()
