#!/usr/bin/env python3
"""Localize changes descriptively using saved alignment scores; no rescoring."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from compute_empirical_means import digest
from plot_cache_utils import CONTEXTS, finite_stats, label_layers

GROUPS=(('F_N','Flip'),('C','Collapse'))


def layer_changes(values):
    """Index l is change from output l-1 to l; omit embedding-to-first layer."""
    result=np.full_like(values,np.nan,dtype=float)
    result[...,2:]=np.diff(values[...,1:],axis=-1)
    return result


def context_contrasts(scores):
    """Within-example b-a gap under s-minus minus each control context."""
    return np.stack([scores[:,0,2]-scores[:,s,2] for s in (1,2)],axis=1)


def curve(ax,x,values,label,color):
    if not len(values):
        return
    ss=[finite_stats(values[:,layer]) for layer in x]
    mean=np.array([s['mean'] if s['mean'] is not None else np.nan for s in ss])
    sem=np.array([s['sem'] if s['sem'] is not None else np.nan for s in ss])
    ax.plot(x,mean,label=label,color=color,lw=1.6)
    ax.fill_between(x,mean-sem,mean+sem,color=color,alpha=.12)


def decorate(ax,x,title,n):
    label_layers(ax,x)
    ax.set_title(title+f' · n={n}',fontsize=10)
    ax.axhline(0,color='black',lw=.6); ax.grid(alpha=.2)
    if n: ax.legend(fontsize=9)
    else: ax.text(.5,.5,'No eligible examples',ha='center',transform=ax.transAxes)


def shared_limits(axes):
    low=min(ax.get_ylim()[0] for ax in axes)
    high=max(ax.get_ylim()[1] for ax in axes)
    for ax in axes: ax.set_ylim(low,high)


def render(scores_path,out_dir,metadata=None):
    out_dir=Path(out_dir)
    with np.load(scores_path,allow_pickle=False) as z:
        scores=z['alignment']; ids=z['ids']; groups=z['groups']
        eligible=z['eligible'] & z['matched']
    if scores.ndim!=4 or scores.shape[1:3]!=(3,3) or scores.shape[-1]<3:
        raise ValueError('Expected [example, three contexts, three metrics, >=3 states]')
    if len(ids)!=len(scores) or len(set(ids.tolist()))!=len(ids):
        raise ValueError('Invalid saved ID coverage')
    delta=layer_changes(scores)
    contrasts=context_contrasts(scores)
    contrast_delta=layer_changes(contrasts)
    x=np.arange(1,scores.shape[-1]); dx=x[1:]
    out_dir.mkdir(parents=True,exist_ok=True)
    rows=[]; coverage={}
    # Same layout as behavior NC figures, but scores here are individual-query
    # cosines to FIXED empirical hidden-state means, never output-head rows.
    definition=(metadata or {}).get('definition','unspecified')
    centering=(metadata or {}).get('centering','unspecified')
    for metric,target in enumerate(('a','b')):
        target_name=f'M[{target}_div]' if definition=='token' else f'M[{target}]'
        fig,axes=plt.subplots(2,3,figsize=(19,9),squeeze=False)
        for s,context in enumerate(CONTEXTS):
            total=0
            for (group,name),color in zip(GROUPS,('#2864B4','#b23a48')):
                keep=(groups==group)&eligible
                total+=int(keep.sum())
                label=f'{name} (n={keep.sum()})'
                curve(axes[0,s],x,scores[keep,s,metric],label,color)
                curve(axes[1,s],dx,delta[keep,s,metric],label,color)
            decorate(axes[0,s],x,context+' · alignment to '+target_name,total)
            decorate(axes[1,s],dx,context+' · change from previous layer',total)
        shared_limits(list(axes[0]));shared_limits(list(axes[1]))
        fig.suptitle(f'Cosine to empirical {target_name} · Flip versus collapse · {definition} classes\n'
                     f'Fixed baseline s− references; leave-one-out; centering: {centering}; bands ±1 SEM')
        fig.tight_layout(rect=(0,0,1,.92))
        fig.savefig(out_dir/f'empirical_{target}_layers.png',dpi=160);plt.close(fig)
    # Directly compare the two behavior groups and their layer-to-layer changes.
    fig,axes=plt.subplots(2,3,figsize=(19,9),squeeze=False)
    for s,context in enumerate(CONTEXTS):
        total=0
        for (group,name),color in zip(GROUPS,('#2864B4','#b23a48')):
            keep=(groups==group)&eligible
            total+=int(keep.sum())
            curve(axes[0,s],x,scores[keep,s,2],f'{name} (n={keep.sum()})',color)
            curve(axes[1,s],dx,delta[keep,s,2],f'{name} (n={keep.sum()})',color)
        decorate(axes[0,s],x,context+' · b − a gap',total)
        decorate(axes[1,s],dx,context+' · change in b − a gap',total)
    shared_limits(list(axes[0])); shared_limits(list(axes[1]))
    fig.suptitle('Behavior divergence by layer\nChange at layer ℓ = gap(ℓ) − gap(ℓ−1); negative: shift toward a relative to b')
    fig.tight_layout(rect=(0,0,1,.92)); fig.savefig(out_dir/'layer_gaps.png',dpi=160); plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(19,9),squeeze=False)
    for row,(group,name) in enumerate(GROUPS):
        keep=(groups==group)&eligible
        coverage[group]=dict(n=int(keep.sum()),ids=ids[keep].tolist())
        for s,context in enumerate(CONTEXTS):
            for metric,label,color in ((0,'Δ a','#2864B4'),(1,'Δ b','#D87516')):
                curve(axes[row,s],dx,delta[keep,s,metric],label,color)
            decorate(axes[row,s],dx,name+' · '+context+' · target changes',int(keep.sum()))
    shared_limits(list(axes.ravel()))
    fig.suptitle('Which target changes at each layer?\nPositive Δ a: stronger a alignment; positive Δ b: stronger b alignment')
    fig.tight_layout(rect=(0,0,1,.92)); fig.savefig(out_dir/'target_layer_changes.png',dpi=160); plt.close(fig)
    # Paired context differences distinguish common answer structure from s− specificity.
    fig,axes=plt.subplots(2,2,figsize=(14,9),squeeze=False)
    for row,(group,name) in enumerate(GROUPS):
        keep=(groups==group)&eligible
        for control,label,color in ((0,'s− minus s+','#7b3294'),(1,'s− minus s₀','#008837')):
            curve(axes[row,0],x,contrasts[keep,control],label,color)
            curve(axes[row,1],dx,contrast_delta[keep,control],label,color)
        decorate(axes[row,0],x,name+' · paired context gap difference',int(keep.sum()))
        decorate(axes[row,1],dx,name+' · layer change in context difference',int(keep.sum()))
        for s,context in enumerate(CONTEXTS):
            for metric,metric_name in enumerate(('a','b','b_minus_a')):
                for layer in x:
                    for measure,values in (('alignment',scores),('layer_change',delta)):
                        rows.append(dict(group=group,context=context,metric=metric_name,measure=measure,
                                         layer=int(layer),**finite_stats(values[keep,s,metric,layer])))
        for control,context in enumerate(('s_minus_minus_s_plus','s_minus_minus_s_null')):
            for layer in x:
                for measure,values in (('paired_gap_difference',contrasts),('paired_gap_difference_change',contrast_delta)):
                    rows.append(dict(group=group,context=context,metric='b_minus_a',measure=measure,
                                     layer=int(layer),**finite_stats(values[keep,control,layer])))
    shared_limits(list(axes[:,0])); shared_limits(list(axes[:,1]))
    fig.suptitle('Is divergence specific to conflicting context?\nDifferences are paired within each example before averaging')
    fig.tight_layout(rect=(0,0,1,.92)); fig.savefig(out_dir/'context_contrasts.png',dpi=160); plt.close(fig)
    with (out_dir/'layer_diagnostics.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
    report=dict(coverage=coverage,scores_sha256=digest(Path(scores_path)),source_metadata=metadata,
                target_figures=['empirical_a_layers.png','empirical_b_layers.png'],
                target_metric='Saved per-example cosine to fixed empirical class means, not NC3 output-head rows; no new scores computed',
                layer_mapping='Index ℓ = output after transformer block ℓ; final returned entry also includes final norm. Embedding index 0 omitted.',
                change_mapping='Change at ℓ uses ℓ−1 → ℓ, starting at 2; not a causal attribution to that block.',
                uncertainty='±1 SEM of per-example quantities; no onset/significance test; groups can contain repeated token classes',
                final_norm='Cached scores cannot separate the final block contribution from final normalization.')
    (out_dir/'layer_diagnostics.json').write_text(json.dumps(report,indent=2)+'\n')
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scores_dir',type=Path,required=True,help='Existing cosine output containing per_example.npz')
    p.add_argument('--out_dir',type=Path,required=True)
    args=p.parse_args()
    if args.out_dir.exists(): p.error('Use a new output directory')
    meta_path=args.scores_dir/'summary.json'
    metadata=json.loads(meta_path.read_text()) if meta_path.is_file() else None
    render(args.scores_dir/'per_example.npz',args.out_dir,metadata)
    print(args.out_dir)


if __name__=='__main__': main()
