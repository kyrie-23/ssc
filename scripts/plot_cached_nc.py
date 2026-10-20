#!/usr/bin/env python3
"""Existing NC metrics on new a_div/b_div cached-state classes, with label nulls."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from compute_empirical_means import digest
from plot_cache_utils import CONTEXTS, label_layers, load_pool, load_readouts
from answer_tokenization import require_current_convention

PANELS = (('nc1_cdnv','NC1 CDNV'),('nc1_log','NC1 late layers (log)'),
          ('vci','VCI'),('norms_var','Class-mean norm variance'),
          ('nc2_etf_error','ETF error'),('log_kern_var','Log-kernel variance'),
          ('nc3_dual_error','NC3 duality error'),('nc4_agree','NC4 agreement'),
          ('simcos_mean','NC3 mean cosine'))


def class_selection(pool, threshold):
    membership=pool['class_index']
    eligible=np.flatnonzero(pool['counts']>=threshold)
    # Token order, not lexicographic string order, determines classifier rows.
    eligible=sorted(eligible,key=lambda cls:int(pool['class_labels'][cls]))
    remap={old:new for new,old in enumerate(eligible)}
    keep=np.array([int(cls) in remap for cls in membership])
    labels=np.array([remap[int(cls)] for cls in membership[keep]],dtype=np.int64)
    tokens=np.array([int(pool['class_labels'][cls]) for cls in eligible],dtype=np.int64)
    return keep,labels,tokens


def load_weights(args,tokens):
    if args.weights_npz:
        with np.load(args.weights_npz,allow_pickle=False) as z:
            saved=z['token_ids']; weights=z['weights']
        if len(set(saved.tolist()))!=len(saved) or weights.ndim!=2 or len(saved)!=len(weights):
            raise ValueError('Invalid token weight archive')
        lookup={int(token):i for i,token in enumerate(saved)}
        weights=np.stack([weights[lookup[int(token)]] for token in tokens])
        return torch.from_numpy(weights).float()
    from plot_state_nc import load_lm_head_rows
    return load_lm_head_rows(str(args.model_dir),tokens)


def resolve_checkpoint(model_dir=None, model_name=None, revision=None):
    """Resolve a real local checkpoint or explicitly requested Hub head shard."""
    if model_name:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import EntryNotFoundError
        try:
            index=Path(hf_hub_download(model_name,'model.safetensors.index.json',revision=revision))
        except EntryNotFoundError:
            return Path(hf_hub_download(model_name,'model.safetensors',revision=revision)).parent
        mapping=json.loads(index.read_text())['weight_map']
        if 'lm_head.weight' not in mapping:
            raise ValueError('Checkpoint has no separate lm_head.weight; expected untied output weights')
        hf_hub_download(model_name,mapping['lm_head.weight'],revision=index.parent.name)
        return index.parent
    folder=Path(model_dir).expanduser().resolve()
    if not folder.is_dir():
        raise ValueError(f'Checkpoint directory does not exist: {folder}. '
                         'Use the actual checkpoint path or --model_name Qwen/Qwen2.5-7B-Instruct.')
    index=folder/'model.safetensors.index.json'
    shard='model.safetensors'
    if index.is_file():
        shard=json.loads(index.read_text())['weight_map'].get('lm_head.weight')
        if not shard:
            raise ValueError('Checkpoint has no separate lm_head.weight')
    if not (folder/shard).is_file():
        raise ValueError(f'Missing output-head checkpoint shard: {folder/shard}')
    return folder


def draw(real,nulls,path,target,n,k):
    colors=('#2864B4','#D87516','#38943e')
    fig,axes=plt.subplots(3,3,figsize=(15,11),sharex=True)
    layers=np.arange(len(real[CONTEXTS[0]]))
    for ax,(key,title) in zip(axes.ravel(),PANELS):
        metric='nc1_cdnv' if key=='nc1_log' else key
        select=layers>=max(1,len(layers)//2) if key=='nc1_log' else np.ones(len(layers),bool)
        for color,context in zip(colors,CONTEXTS):
            y=np.array([r[metric] for r in real[context]],float)
            null=np.array([[r[metric] for r in run] for run in nulls[context]],float)
            # Undefined embedding-state metrics remain missing, never zero-filled.
            avg=np.array([np.mean(col[np.isfinite(col)]) if np.isfinite(col).any() else np.nan for col in null.T])
            ax.plot(layers[select],y[select],color=color,label=context,lw=1.6)
            ax.plot(layers[select],avg[select],color=color,ls=':',lw=1.5)
        if key=='nc1_log': ax.set_yscale('log')
        ax.set_title(title); ax.grid(alpha=.2)
        label_layers(ax,layers[select])
    axes[0,0].legend()
    fig.suptitle(f'NC suite · {target}_div gold-token classes · N={n}, K={k}\n'
                 'Solid: real labels; dotted: shuffled-label mean; same examples across contexts')
    fig.tight_layout(rect=(0,0,1,.94)); fig.savefig(path,dpi=160); plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run_dir',type=Path,required=True)
    p.add_argument('--means_dir',type=Path)
    source=p.add_mutually_exclusive_group(required=True)
    source.add_argument('--model_dir',type=Path,help='Matching local model checkpoint; reads only lm_head rows')
    source.add_argument('--model_name',help='Matching Hugging Face model ID; cache or download head shard')
    source.add_argument('--weights_npz',type=Path,help='Alternative: token_ids and matching output-head weights')
    p.add_argument('--revision',help='Pinned Hugging Face revision for --model_name')
    p.add_argument('--min_per_class',type=int,default=5,help='Total class size for aggregate NC (not LOO)')
    p.add_argument('--n_shuffles',type=int,default=1)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--tile_size',type=int,default=1024)
    p.add_argument('--out_dir',type=Path,required=True)
    args=p.parse_args()
    if args.out_dir.exists() or min(args.min_per_class,args.n_shuffles,args.tile_size)<1:
        p.error('Use a new output directory and positive counts')
    try:
        if args.weights_npz:
            if not args.weights_npz.is_file():
                raise ValueError(f'Missing weight archive: {args.weights_npz}')
        else:
            args.model_dir=resolve_checkpoint(args.model_dir,args.model_name,args.revision)
    except (ValueError,KeyError) as exc:
        p.error(str(exc))
    try:
        from get_nc import _run_nc_per_layer
    except ModuleNotFoundError as exc:
        if exc.name and exc.name.startswith('neural_collapse'):
            p.error('Install requirements-nc.txt for the original NC metric implementation')
        raise
    means=args.means_dir or args.run_dir/'means_sminus'
    metadata=json.loads((means/'metadata.json').read_text())
    require_current_convention(metadata)
    if metadata['state']!='s_minus' or digest(args.run_dir/'readouts/s_minus.npz') not in metadata['inputs'].values():
        raise ValueError('Token class assignments must match this baseline cache')
    ids,states=load_readouts(args.run_dir)
    args.out_dir.mkdir(parents=True)
    report=dict(targets={},min_total_class_size=args.min_per_class,n_shuffles=args.n_shuffles,seed=args.seed,
                metric_definition='Unmodified compute_layer_nc_metrics from get_nc.py; NC3/NC4 use output-head rows',
                null='Permutation of example class labels; states and output-head rows fixed; class counts preserved',
                cohort='Per-target class-size filter; same IDs across contexts, potentially different IDs between a and b',
                inference='None; local checkpoint output weights only',
                weight_source=dict(model_dir=str(args.model_dir),model_name=args.model_name,revision=args.revision,
                                   weights_npz=str(args.weights_npz)),
                source_hashes={str(path):digest(path) for path in [means/'metadata.json',
                    Path(__file__).with_name('get_nc.py'),
                    *[args.run_dir/'readouts'/(context+'.npz') for context in CONTEXTS]]})
    for target in ('a','b'):
        pool_path=means/f'token_{target}.npz'
        pool=load_pool(pool_path,ids)
        keep,labels,tokens=class_selection(pool,args.min_per_class)
        info=dict(n_examples=int(keep.sum()),n_classes=len(tokens),ids=ids[keep].tolist(),token_ids=tokens.tolist(),
                  pool_sha256=digest(pool_path))
        report['targets'][target]=info
        if len(tokens)<2:
            info['status']='not_estimable_fewer_than_two_classes'
            continue
        weights=load_weights(args,tokens)
        if weights.shape!=(len(tokens),states['s_minus'].shape[-1]) or not torch.isfinite(weights).all():
            raise ValueError('Output-head weights do not match cached states')
        np.savez_compressed(args.out_dir/f'weights_{target}.npz',token_ids=tokens,weights=weights.numpy())
        rng=np.random.default_rng(args.seed)
        permutations=[rng.permutation(labels) for _ in range(args.n_shuffles)]
        real,nulls={},{}
        rows=[]
        for context in CONTEXTS:
            h=states[context][keep]
            real[context]=_run_nc_per_layer(h,labels,weights,max(args.tile_size,len(tokens)),'log')
            nulls[context]=[_run_nc_per_layer(h,shuffled,weights,max(args.tile_size,len(tokens)),'log') for shuffled in permutations]
            for condition,index,results in [('real',-1,real[context])]+[('shuffled',i,r) for i,r in enumerate(nulls[context])]:
                rows.extend(dict(context=context,condition=condition,shuffle_index=index,**r) for r in results)
        with (args.out_dir/f'nc_{target}.csv').open('w') as stream:
            writer=csv.DictWriter(stream,fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)
        np.savez_compressed(args.out_dir/f'labels_{target}.npz',ids=ids[keep],labels=labels,shuffled=np.stack(permutations),token_ids=tokens)
        draw(real,nulls,args.out_dir/f'nc_{target}.png',target,int(keep.sum()),len(tokens))
        info['status']='complete'
    (args.out_dir/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:{name:v for name,v in value.items() if name not in ('ids','token_ids')} for k,value in report['targets'].items()},indent=2))


if __name__=='__main__': main()
