#!/usr/bin/env python3
"""Overlay saved a_div/b_div prototype cosine for the same s-minus collapse cases."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from compute_empirical_means import digest,validate_ids
from plot_cache_utils import finite_stats,label_layers
from plot_layer_diagnostics import curve


def render(scores_dir,out_dir):
    scores_dir,out_dir=Path(scores_dir),Path(out_dir)
    if out_dir.exists():raise ValueError('Use a new output directory')
    metadata=json.loads((scores_dir/'summary.json').read_text())
    if metadata.get('definition')!='token':raise ValueError('Expected answer-token prototype scores')
    path=scores_dir/'per_example.npz'
    with np.load(path,allow_pickle=False) as z:
        ids=validate_ids(z['ids']);scores=z['alignment'];groups=z['groups']
        eligible=z['eligible'];matched=z['matched']
    if scores.ndim!=4 or scores.shape[:3]!=(len(ids),3,3) or scores.shape[-1]<2:
        raise ValueError('Expected scores [example, three contexts, three targets, embedding+layers]')
    if any(v.shape!=(len(ids),) for v in (groups,eligible,matched)):
        raise ValueError('Group/eligibility dimensions differ from IDs')
    if eligible.dtype!=np.bool_ or matched.dtype!=np.bool_:
        raise ValueError('Expected boolean eligibility masks')
    keep=(groups=='C')&eligible&matched
    n=int(keep.sum())
    if not n:raise ValueError('No eligible collapse cases with both prototype targets')
    # Context order and target order match plot_behavior_alignment.py. Exclude
    # the embedding entry, retain the final state including final normalization.
    values=scores[keep,0,:2,:]
    if not np.isfinite(values[:,:,1:]).all():raise ValueError('Nonfinite selected prototype scores')
    x=np.arange(1,scores.shape[-1]);rows=[]
    fig,ax=plt.subplots(figsize=(10,5.5))
    for index,(target,color) in enumerate((('a_div','#2864B4'),('b_div','#D87516'))):
        curve(ax,x,values[:,index],target,color)
        for layer in x:
            rows.append(dict(target=target,layer=int(layer),**finite_stats(values[:,index,layer])))
    label_layers(ax,x);ax.axhline(0,color='black',lw=.6);ax.grid(alpha=.2)
    ax.set_ylabel('Cosine to fixed empirical token-class prototype')
    ax.set_title(f'Collapse · s− · a_div and b_div prototype alignment · N={n}\n'
        f'Fixed baseline s− references; leave-one-out; centering: {metadata.get("centering","unspecified")}; ±1 SEM',fontsize=11)
    ax.legend();fig.tight_layout()
    out_dir.mkdir(parents=True)
    fig.savefig(out_dir/'collapse_sminus_prototypes.png',dpi=180);plt.close(fig)
    with (out_dir/'collapse_sminus_prototypes.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
    report=dict(n=n,ids=ids[keep].tolist(),group='C',context='s_minus',
        centering=metadata.get('centering'),rule=metadata.get('rule'),
        references=metadata.get('references'),min_remaining=metadata.get('min_remaining'),
        metric='Individual-query cosine to fixed empirical token-class means; NOT NC3',
        uncertainty='±1 SEM across examples; no inference about independent facts or reference uncertainty',
        cohort='Identical examples for a_div and b_div; existing eligible & matched masks retained',
        hashes={str(q):digest(q) for q in (path,scores_dir/'summary.json',Path(__file__))})
    (out_dir/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(f'N={n}; saved {out_dir / "collapse_sminus_prototypes.png"}')
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scores_dir',type=Path,required=True,help='plot_behavior_alignment.py output containing per_example.npz')
    p.add_argument('--out_dir',type=Path,required=True)
    args=p.parse_args();render(args.scores_dir,args.out_dir)


if __name__=='__main__':main()
