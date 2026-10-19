#!/usr/bin/env python3
"""Overlay a_div/b_div NC3 from saved behavior-NC CSVs; no recomputation."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from compute_empirical_means import digest
from plot_cache_utils import CONTEXTS, label_layers


def read_curves(path,metric):
    with Path(path).open() as stream: rows=list(csv.DictReader(stream))
    result={}
    for group in ('F_N','C'):
        for context in CONTEXTS:
            real=sorted((r for r in rows if r['group']==group and r['context']==context and r['condition']=='real'),key=lambda r:int(r['layer']))
            if not real: raise ValueError(f'Missing {group}/{context} real NC values in {path}')
            layers=np.array([int(r['layer']) for r in real])
            if len(set(layers))!=len(layers): raise ValueError('Duplicate real layer rows')
            counts={(int(float(r['n_samples'])),int(float(r['n_classes']))) for r in real}
            if len(counts)!=1: raise ValueError('Cohort counts change across layers')
            n,k=counts.pop()
            shuffled=[r for r in rows if r['group']==group and r['context']==context and r['condition']=='shuffled']
            null=[]
            for layer in layers:
                values=np.array([float(r[metric]) for r in shuffled if int(r['layer'])==layer])
                values=values[np.isfinite(values)]
                null.append(float(values.mean()) if len(values) else np.nan)
            result[group,context]=dict(layers=layers,real=np.array([float(r[metric]) for r in real]),
                                       null=np.array(null),n=n,k=k)
    return result


def render(nc_dir,out_dir,metric='simcos_mean'):
    nc_dir,out_dir=Path(nc_dir),Path(out_dir)
    if out_dir.exists(): raise ValueError('Use a new output directory')
    paths={target:nc_dir/f'nc_{target}.csv' for target in ('a','b')}
    curves={target:read_curves(path,metric) for target,path in paths.items()}
    title={'simcos_mean':'NC3 mean cosine to output-head rows','nc3_dual_error':'NC3 duality error'}[metric]
    for key in curves['a']:
        if not np.array_equal(curves['a'][key]['layers'],curves['b'][key]['layers']):
            raise ValueError('a/b layer indices differ')
    out_dir.mkdir(parents=True)
    for change,filename in ((False,'nc3_targets.png'),(True,'nc3_target_changes.png')):
        fig,axes=plt.subplots(2,3,figsize=(19,9),squeeze=False)
        for row,(group,name) in enumerate((('F_N','Flip'),('C','Collapse'))):
            for col,context in enumerate(CONTEXTS):
                ax=axes[row,col]
                for target,color in (('a','#2864B4'),('b','#D87516')):
                    data=curves[target][group,context]
                    x=data['layers'][1:] if change else data['layers']
                    y=np.diff(data['real']) if change else data['real']
                    null=np.diff(data['null']) if change else data['null']
                    ax.plot(x,y,color=color,label=f'{target}_div (n={data["n"]}, K={data["k"]})')
                    ax.plot(x,null,color=color,ls=':',alpha=.7)
                label_layers(ax,x);ax.axhline(0,color='black',lw=.5);ax.grid(alpha=.2)
                ax.set_title(f'{name} · {context}');ax.legend(fontsize=9)
        low=min(ax.get_ylim()[0] for ax in axes.ravel());high=max(ax.get_ylim()[1] for ax in axes.ravel())
        for ax in axes.ravel(): ax.set_ylim(low,high)
        fig.suptitle(title+(' · change from previous layer' if change else '')+' · a_div versus b_div\n'
                     'Solid: real labels; dotted: shuffled-label mean. Target-specific cohorts; not a paired a−b comparison.')
        fig.tight_layout(rect=(0,0,1,.92));fig.savefig(out_dir/filename,dpi=160);plt.close(fig)
    report=dict(metric=metric,cohort='Original target-specific cohorts retained, not matched between a/b',
                source_hashes={str(path):digest(path) for path in paths.values()},
                coverage={target:{group:dict(n=curves[target][group,CONTEXTS[0]]['n'],
                                                k=curves[target][group,CONTEXTS[0]]['k']) for group in ('F_N','C')} for target in ('a','b')})
    (out_dir/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--nc_dir',type=Path,required=True,help='Existing plot_behavior_nc.py output folder')
    p.add_argument('--out_dir',type=Path,required=True)
    p.add_argument('--metric',choices=('simcos_mean','nc3_dual_error'),default='simcos_mean')
    args=p.parse_args()
    render(args.nc_dir,args.out_dir,args.metric)
    print(args.out_dir)


if __name__=='__main__': main()
