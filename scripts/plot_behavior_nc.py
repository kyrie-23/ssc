#!/usr/bin/env python3
"""Within-behavior NC geometry and layer changes, using common gold-token classes."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from compute_empirical_means import digest, load_records
from plot_cache_utils import CONTEXTS, label_layers, load_pool, load_readouts
from plot_cached_nc import load_weights, resolve_checkpoint
from answer_tokenization import require_current_convention, TOKEN_CONVENTION

METRICS=(('nc1_cdnv','NC1 CDNV'),('nc3_dual_error','NC3 duality error'),
         ('simcos_mean','NC3 mean cosine to output-head rows'),('nc4_agree','NC4 agreement'))
GROUPS=(('F_N','Flip','#2864B4'),('C','Collapse','#b23a48'))


def select_groups(pool,groups,eligible,threshold):
    """Same token classes across behaviors; same examples across contexts."""
    index=pool['class_index']
    counts={group:Counter(index[(groups==group)&eligible&(index>=0)].tolist()) for group,_,_ in GROUPS}
    common=set(counts['F_N'])&set(counts['C'])
    common=sorted((c for c in common if all(counts[g][c]>=threshold for g,_,_ in GROUPS)),
                  key=lambda c:int(pool['class_labels'][c]))
    mapping={old:new for new,old in enumerate(common)}
    tokens=np.array([int(pool['class_labels'][c]) for c in common],dtype=np.int64)
    result={}
    for group,_,_ in GROUPS:
        keep=(groups==group)&eligible&np.isin(index,common)
        y=np.array([mapping[int(c)] for c in index[keep]],dtype=np.int64)
        result[group]=(keep,y)
    return tokens,result,counts


def metric_curves(results,nulls,out_dir,target):
    changes=[]
    for key,title in METRICS:
        fig,axes=plt.subplots(2,3,figsize=(19,9),squeeze=False)
        for s,context in enumerate(CONTEXTS):
            for group,name,color in GROUPS:
                data=results[group][context]
                layers=np.array([r['layer'] for r in data])
                y=np.array([r[key] for r in data])
                shuffled=np.array([[r[key] for r in run] for run in nulls[group][context]])
                null=np.array([col[np.isfinite(col)].mean() if np.isfinite(col).any() else np.nan for col in shuffled.T])
                label=f'{name} (n={int(data[0]["n_samples"])})'
                axes[0,s].plot(layers,y,label=label,color=color)
                axes[0,s].plot(layers,null,color=color,ls=':',alpha=.7)
                if len(layers)>1:
                    axes[1,s].plot(layers[1:],np.diff(y),label=label,color=color)
                    axes[1,s].plot(layers[1:],np.diff(null),color=color,ls=':',alpha=.7)
                for i,layer in enumerate(layers):
                    changes.append(dict(target=target,group=group,context=context,metric=key,layer=int(layer),
                                        value=float(y[i]),change='' if i==0 else float(y[i]-y[i-1])))
            for row in range(2):
                ax=axes[row,s]; label_layers(ax,layers if row==0 else layers[1:])
                ax.set_title(context+' · '+('value' if row==0 else 'change from previous layer'))
                ax.grid(alpha=.2);ax.axhline(0,color='black',lw=.5);ax.legend()
        for row in range(2):
            lo=min(ax.get_ylim()[0] for ax in axes[row]);hi=max(ax.get_ylim()[1] for ax in axes[row])
            for ax in axes[row]: ax.set_ylim(lo,hi)
        k=int(results['F_N'][CONTEXTS[0]][0]['n_classes'])
        fig.suptitle(f'{target}_div · {title} · Flip versus collapse · K={k} shared classes\n'
                     'Solid: true labels; dotted: shuffled-label mean. Aggregate metrics; no SEM bands.')
        fig.tight_layout(rect=(0,0,1,.92));fig.savefig(out_dir/f'nc_{target}_{key}_layers.png',dpi=150);plt.close(fig)
    return changes


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run_dir',type=Path,required=True)
    p.add_argument('--means_dir',type=Path)
    p.add_argument('--audit',type=Path)
    p.add_argument('--rule',choices=('soft','token'),default='soft')
    source=p.add_mutually_exclusive_group(required=True)
    source.add_argument('--model_name')
    source.add_argument('--model_dir',type=Path)
    source.add_argument('--weights_npz',type=Path)
    p.add_argument('--revision')
    p.add_argument('--min_per_class',type=int,default=2,help='Minimum per token class WITHIN EACH behavior group (default: 2)')
    p.add_argument('--n_shuffles',type=int,default=1)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--tile_size',type=int,default=1024)
    p.add_argument('--out_dir',type=Path,required=True)
    args=p.parse_args()
    if args.out_dir.exists() or args.min_per_class<2 or min(args.n_shuffles,args.tile_size)<1:
        p.error('Use a new directory, min_per_class>=2, and positive shuffle/tile counts')
    if args.weights_npz and not args.weights_npz.is_file(): p.error('Missing output-head weights archive')
    if not args.weights_npz:
        args.model_dir=resolve_checkpoint(args.model_dir,args.model_name,args.revision)
    from get_nc import _run_nc_per_layer
    means=args.means_dir or args.run_dir/'means_sminus'
    audit_path=args.audit or args.run_dir/'cleaning/audited.jsonl'
    metadata=json.loads((means/'metadata.json').read_text())
    require_current_convention(metadata)
    if metadata['state']!='s_minus' or digest(args.run_dir/'readouts/s_minus.npz') not in metadata['inputs'].values():
        raise ValueError('Token memberships do not match this baseline cache')
    ids,states=load_readouts(args.run_dir)
    if states['s_minus'].shape[1]<3: raise ValueError('Need at least two transformer states')
    records=load_records(audit_path)
    if args.rule=='token' and any(r['cleaning']['labels'].get('token_convention_id')!=TOKEN_CONVENTION for r in records.values()):
        raise ValueError('Legacy token behavior labels: rerun audit_cleaning.py in a new directory')
    if set(ids)!=set(records): raise ValueError('Audit/cache ID coverage mismatch')
    groups=np.array([records[sid]['cleaning']['labels']['group_'+args.rule] for sid in ids])
    eligible=np.array([records[sid]['cleaning']['eligible'][args.rule] for sid in ids],bool)
    args.out_dir.mkdir(parents=True)
    summary=dict(targets={},rule=args.rule,min_per_class_within_group=args.min_per_class,
        class_policy='Intersection of gold-token classes meeting threshold in BOTH eligible behavior groups',
        interpretation='NC means/statistics are recomputed per behavior and context; NOT fixed-reference prototype alignment',
        weights='NC3/NC4 use original output-head rows; NC4 is in-cohort classifier/NCC agreement',
        limitations='Class counts/proportions and answer identities may differ across a/b targets; no uncertainty/significance estimate',
        layer_policy='Embedding omitted; final state includes last block plus final normalization',
        configuration={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
        hashes={str(path):digest(path) for path in [audit_path,means/'metadata.json',
            Path(__file__).with_name('get_nc.py'),*[args.run_dir/'readouts'/f'{c}.npz' for c in CONTEXTS]]})
    for target in ('a','b'):
        pool_path=means/f'token_{target}.npz'
        pool=load_pool(pool_path,ids)
        tokens,selections,counts=select_groups(pool,groups,eligible,args.min_per_class)
        info=dict(n_common_classes=len(tokens),token_ids=tokens.tolist(),pool_sha256=digest(pool_path),groups={},
                  observed_class_counts={g:{str(pool['class_labels'][c]):n for c,n in count.items()} for g,count in counts.items()})
        summary['targets'][target]=info
        for group,_,_ in GROUPS:
            keep,y=selections[group]
            info['groups'][group]=dict(eligible_behavior=int(((groups==group)&eligible).sum()),
                retained=int(keep.sum()),ids=ids[keep].tolist(),class_counts=np.bincount(y,minlength=len(tokens)).tolist())
        if len(tokens)<2:
            info['status']='not_estimable_fewer_than_two_common_classes'
            print(target,info['status'],flush=True)
            continue
        weights=load_weights(args,tokens)
        if weights.shape!=(len(tokens),states['s_minus'].shape[-1]) or not torch.isfinite(weights).all():
            raise ValueError('Output weights and state dimensions differ')
        np.savez_compressed(args.out_dir/f'weights_{target}.npz',token_ids=tokens,weights=weights.numpy())
        results,nulls={},{};all_rows=[]
        for group,_,_ in GROUPS:
            keep,y=selections[group]
            permutations=[np.random.default_rng(args.seed+i).permutation(y) for i in range(args.n_shuffles)]
            np.savez_compressed(args.out_dir/f'cohort_{target}_{group}.npz',ids=ids[keep],labels=y,
                                shuffled=np.stack(permutations),token_ids=tokens)
            results[group],nulls[group]={},{}
            for context in CONTEXTS:
                # Shift returned indices back to actual layer outputs after omitting embedding.
                h=states[context][keep,1:]
                def calculate(labels):
                    rows=_run_nc_per_layer(h,labels,weights,max(args.tile_size,len(tokens)),'log')
                    for row in rows: row['layer']+=1
                    return rows
                real=calculate(y)
                shuffled=[calculate(labels) for labels in permutations]
                results[group][context]=real;nulls[group][context]=shuffled
                for condition,index,rows in [('real',-1,real)]+[('shuffled',i,rows) for i,rows in enumerate(shuffled)]:
                    all_rows.extend(dict(target=target,group=group,context=context,condition=condition,shuffle_index=index,**row) for row in rows)
                # Incremental checkpoint: metrics survive a later calculation failure.
                with (args.out_dir/f'nc_{target}.csv').open('w') as stream:
                    writer=csv.DictWriter(stream,fieldnames=all_rows[0].keys());writer.writeheader();writer.writerows(all_rows)
        changes=metric_curves(results,nulls,args.out_dir,target)
        with (args.out_dir/f'nc_{target}_layer_changes.csv').open('w') as stream:
            writer=csv.DictWriter(stream,fieldnames=changes[0].keys());writer.writeheader();writer.writerows(changes)
        info['status']='complete'
    (args.out_dir/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary['targets'],indent=2))


if __name__=='__main__': main()
