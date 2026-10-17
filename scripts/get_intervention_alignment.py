#!/usr/bin/env python3
"""Paired −D experiment on the existing 2k runs; PI intervention is imported unchanged.

For baseline-selected C_recollapse examples, capture all three contexts before
and after suppression. Use baseline s-minus token-class prototypes and centering
for every condition, excluding the query's cached state (fixed leave-one-out).
Prototype labels come from the exact cached responses, not regenerated answers.
Final hidden_states entry is model-normalized, as in the original state caches.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
from contextlib import nullcontext
from collections import Counter

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from multihop_data_loader import load_samples
from layer_tri_support import _auto_max_length
from evidence_knowledge_competition import rebuild_triplet_with_explicit_gold_b
from ekc_circuit_utils import candidate_first_div_token_ids, find_decoder_layers, tokenize_with_truncation
from ekc_trajectory_intervention import get_d_direction, TrajectoryHookContext, build_real_window

DATASETS = ('hotpot', '2wikimultihop', 'musique')
STATES = ('s_minus', 's_plus', 's_null')
LABELS = ('s⁻: conflicting context', 's⁺: correct context', 's₀: redacted context')
METRICS = ('align_a', 'align_b', 'gap')


def digest(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def stats(x):
    x = np.asarray(x)
    x = x[np.isfinite(x)]
    return {'n': len(x), 'mean': float(x.mean()) if len(x) else None,
            'sem': float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else None}


def cosine(h, v):
    den = np.linalg.norm(h, axis=-1) * np.linalg.norm(v, axis=-1)
    return np.divide(np.sum(h * v, axis=-1), den,
                     out=np.full(den.shape, np.nan), where=den > 0)


class BaselineReferences:
    """Fixed per-query references; never estimated from intervened states."""
    def __init__(self, run, responses, tokenizer, min_count):
        with np.load(run / 'hidden_states.npz', allow_pickle=True) as z:
            self.ids = [str(i) for i in z['ids']]
            self.h = z['H_s_minus'].astype(np.float64)
            saved_b = z['token_ids'][z['Y']]
        self.lookup = {sid: i for i, sid in enumerate(self.ids)}
        self.tokens = np.array([candidate_first_div_token_ids(
            tokenizer, responses[sid]['gold_a'], responses[sid]['gold_b'])[:2]
            for sid in self.ids])
        if not np.array_equal(saved_b, self.tokens[:, 1]):
            raise ValueError('Cached answers do not match saved hidden-state token labels')
        self.valid = (self.tokens[:, 0] >= 0) & (self.tokens[:, 1] >= 0)
        self.valid &= self.tokens[:, 0] != self.tokens[:, 1]
        self.n = int(self.valid.sum())
        self.total = self.h[self.valid].sum(axis=0)
        self.min_count = min_count
        self.pools = []
        for col in range(2):
            pool = {}
            for token in np.unique(self.tokens[self.valid, col]):
                mask = self.valid & (self.tokens[:, col] == token)
                pool[int(token)] = (int(mask.sum()), self.h[mask].sum(axis=0))
            self.pools.append(pool)

    def query(self, sid, a, b_tokens):
        idx = self.lookup.get(sid)
        own = idx is not None and self.valid[idx]
        h_own = self.h[idx] if own else 0
        center = (self.total - h_own) / (self.n - int(own))
        def proto(col, token):
            if token not in self.pools[col]:
                return None
            n, total = self.pools[col][token]
            member = own and self.tokens[idx, col] == token
            n = n - int(member)
            if n < self.min_count:
                return None
            return (total - (h_own if member else 0)) / n
        pa = proto(0, a)
        bs = [proto(1, t) for t in b_tokens]
        available = [b for b in bs if b is not None]
        pb = np.mean(available, axis=0) if available else None
        return center, pa, pb, len(available), len(bs)

    def save(self, path):
        data = {'ids': np.array(self.ids), 'valid': self.valid,
                'tokens': self.tokens, 'global_sum': self.total,
                'n': np.array(self.n), 'min_per_class': np.array(self.min_count)}
        for col, name in enumerate(('a', 'b')):
            ids = sorted(i for i, (n, _) in self.pools[col].items() if n >= self.min_count)
            data[name + '_class_ids'] = np.array(ids)
            data[name + '_counts'] = np.array([self.pools[col][i][0] for i in ids])
            data[name + '_sums'] = (np.stack([self.pools[col][i][1] for i in ids]) if ids else np.empty((0, *self.h.shape[1:])))
        np.savez_compressed(path, **data)


@torch.inference_mode()
def capture(model, tokens, a, b, ctx):
    with ctx:
        out = model(input_ids=tokens, output_hidden_states=True, use_cache=False)
    h = torch.stack([v[0, -1] for v in out.hidden_states]).float().cpu().numpy()
    margin = float((out.logits[0, -1, b].float() - out.logits[0, -1, a].float()).item())
    return h, margin


def summarize_plot(outdir, dataset):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    with np.load(outdir / 'per_pair.npz') as z:
        values = z['alignment']  # pair, state, pre/post, metric, layer
        margins = z['margin']
        ids = z['ids']
    rows = []
    for s, state in enumerate(STATES):
        for m, metric in enumerate(METRICS):
            for layer in range(values.shape[-1]):
                for phase in range(2):
                    rows.append({'state': state, 'metric': metric, 'layer': layer,
                                 'phase': ('baseline', 'suppressed')[phase],
                                 **stats(values[:, s, phase, m, layer])})
                rows.append({'state': state, 'metric': metric, 'layer': layer,
                             'phase': 'paired_change',
                             **stats(values[:, s, 1, m, layer] - values[:, s, 0, m, layer])})
    with open(outdir / 'per_layer.csv', 'w') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader(); writer.writerows(rows)
    summary = {'dataset': dataset, 'n_pairs': len(ids), 'final_layer': {}}
    for s, state in enumerate(STATES):
        summary['final_layer'][state] = {
            metric: {phase: stats(values[:, s, j, m, -1])
                     for j, phase in enumerate(('baseline', 'suppressed'))}
            for m, metric in enumerate(METRICS)}
        summary['final_layer'][state]['margin_change_b_minus_a'] = stats(margins[:, s, 1] - margins[:, s, 0])
    # Distance to each untreated reference uses the same paired finite subset.
    # Negative change means the s-minus gap moved closer to that reference.
    summary['distance_to_untreated_reference'] = {}
    for s in (1, 2):
        reference = values[:, s, 0, 2, -1]
        pre = values[:, 0, 0, 2, -1] - reference
        post = values[:, 0, 1, 2, -1] - reference
        summary['distance_to_untreated_reference'][STATES[s]] = {
            'final_absolute_gap_distance_change': stats(np.abs(post) - np.abs(pre))}
    write_json(outdir / 'summary.json', summary)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharex=True)
    draw(axes, values)
    axes[0].legend(fontsize=7)
    fig.suptitle(f'{dataset} · 2k source run · C_recollapse n={len(ids)} · fixed baseline references')
    fig.tight_layout()
    fig.savefig(outdir / 'curves.png', dpi=170)
    plt.close(fig)
    return summary


def draw(axes, values):
    colors = ('#b23a48', '#2369bd', '#737373')
    for m, ax in enumerate(axes):
        for s in range(3):
            for phase in range(2):
                x = values[:, s, phase, m]
                ss = [stats(x[:, l]) for l in range(x.shape[1])]
                y = np.array([v['mean'] if v['mean'] is not None else np.nan for v in ss])
                sem = np.array([v['sem'] if v['sem'] is not None else np.nan for v in ss])
                layers = np.arange(len(y))
                ax.plot(layers, y, color=colors[s], ls='--' if phase == 0 else '-',
                        label=LABELS[s] + (' baseline' if phase == 0 else ' −D'))
                ax.fill_between(layers, y-sem, y+sem, color=colors[s], alpha=.08)
        valid_n = int(np.isfinite(values[:, 0, 0, m, -1]).sum())
        ax.set_title(('Alignment to a prototype', 'Alignment to b prototype', 'Alignment gap: a − b')[m] + f' (n={valid_n})')
        if valid_n == 0:
            ax.text(.5, .5, 'No eligible independent prototypes', ha='center', transform=ax.transAxes)
        ax.set_xlabel('Hidden-state index (last = final norm)')
        ax.set_ylabel('Centered cosine' if m < 2 else 'Cosine difference')
        ax.axhline(0, color='black', lw=.6, alpha=.3)
        ax.grid(alpha=.15)


def combined(root, datasets):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(datasets), 3, figsize=(16, 4.3 * len(datasets)), squeeze=False)
    for row, dataset in enumerate(datasets):
        path = root / f'qwen_{dataset}_2k' / 'intervention_alignment' / 'per_pair.npz'
        with np.load(path) as z:
            draw(axes[row], z['alignment'])
            axes[row, 0].set_ylabel(f'{dataset} · n={len(z["ids"])}\nCentered cosine')
    axes[0, 0].legend(fontsize=6)
    fig.suptitle('−D suppression · fixed baseline prototypes · dashed: baseline, solid: suppressed\n'
                 'All three contexts; shaded bands ±1 SEM across paired examples', fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, .96))
    target = root / 'fig_prior_suppression_intervention_2k.png'
    fig.savefig(target, dpi=180)
    plt.close(fig)
    print(f'Wrote {target}', flush=True)


def run_dataset(args, dataset, model, tokenizer):
    run = args.root / f'qwen_{dataset}_2k'
    outdir = run / 'intervention_alignment'
    outdir.mkdir(exist_ok=True)
    responses = {r['id']: r for r in map(json.loads, (run / 'tri_responses.jsonl').read_text().splitlines())}
    config_keys = ('model_name', 'torch_dtype', 'load_n_pairs', 'seed', 'min_per_class',
                   'scheme', 'window_mode', 'late_recollapse_min_frac', 'lam', 'max_length')
    config = {k: getattr(args, k) for k in config_keys}
    config['dataset'] = dataset
    config_path = outdir / 'checkpoint_config.json'
    if args.resume and (outdir / 'per_pair.npz').exists():
        if not config_path.exists() or json.loads(config_path.read_text())['configuration'] != config:
            raise ValueError('Cannot resume: missing or incompatible checkpoint configuration')
    else:
        write_json(config_path, {'configuration': config, 'source_sha256': digest(Path(__file__))})
    refs = BaselineReferences(run, responses, tokenizer, args.min_per_class)
    refs.save(outdir / 'baseline_references.npz')
    traj_path = ROOT / 'outputs' / 'ekc_trajectory' / f'qwen_{dataset}' / 'ekc_trajectory_per_pair.npz'
    with np.load(traj_path, allow_pickle=True) as z:
        candidates = [(str(i), int(t)) for i, g, t in zip(z['ids'], z[args.scheme+'_sub_group'], z[args.scheme+'_tau_down'])
                      if str(g) == 'C_recollapse' and int(t) >= 0 and str(i) in responses]
    if args.n_pairs_max:
        candidates = candidates[:args.n_pairs_max]
    raw = {str(r['id']): r for r in load_samples(dataset, args.load_n_pairs, args.seed, short_answer_max_words=5)}
    layers = len(find_decoder_layers(model))
    max_length = args.max_length or _auto_max_length(dataset, args.model_name)
    results, margins, ids, windows, applied, diagnostics, skipped = [], [], [], [], [], [], []
    if args.resume and (outdir / 'per_pair.npz').exists():
        with np.load(outdir / 'per_pair.npz') as saved:
            ids = saved['ids'].tolist()
            results = list(saved['alignment'])
            margins = list(saved['margin'])
            applied = list(saved['applied'])
            windows = [np.flatnonzero(w).tolist() for w in saved['window_mask']]
        if not set(ids).issubset({sid for sid, _ in candidates}):
            raise ValueError('Checkpoint contains IDs outside requested candidate set')
        details = outdir / 'checkpoint_details.json'
        diagnostics = (json.loads(details.read_text()) if details.exists() else
                       [{'id': sid, 'resumed_from_original_run': True,
                         'note': 'Original run saved scores and edit masks; per-layer projections were not checkpointed'} for sid in ids])
    resumed_count = len(ids)
    print(f'{dataset}: resuming {resumed_count} completed pairs', flush=True)
    print(f'{dataset}: {len(responses)} cached responses; {len(candidates)} recollapse candidates', flush=True)
    for sid, tau in candidates:
        if sid in ids:
            continue
        response = responses[sid]
        trip = rebuild_triplet_with_explicit_gold_b(raw[sid], response['gold_b']) if sid in raw else None
        if trip is None:
            skipped.append({'id': sid, 'reason': 'raw sample missing or prompt reconstruction failed'}); continue
        if trip['gold_a'] != response['gold_a']:
            raise ValueError(f'{sid}: cached gold_a disagrees with reconstructed prompt')
        info = get_d_direction(tokenizer, model, response['gold_a'], response['gold_b'])
        if info is None:
            skipped.append({'id': sid, 'reason': 'no divergent answer token'}); continue
        direction, a, b = info
        bt = tokenizer.encode(' ' + response['gold_b'].strip(), add_special_tokens=False)
        center, pa, pb, b_available, b_total = refs.query(sid, a, bt)
        window = build_real_window(tau, layers, mode=args.window_mode,
                                  late_recollapse_min_frac=args.late_recollapse_min_frac)
        if not window:
            skipped.append({'id': sid, 'reason': 'empty intervention window'}); continue
        values = np.full((3, 2, 3, layers+1), np.nan)
        margin = np.empty((3, 2))
        applied_pair = np.zeros((3, layers), dtype=np.int32)
        diag = {'id': sid, 'a_prototype_available': pa is not None,
                'b_tokens_available': b_available, 'b_tokens_total': b_total,
                'a_div': a, 'b_div': b,
                'shared_prefix_tokens': candidate_first_div_token_ids(tokenizer, response['gold_a'], response['gold_b'])[2],
                'contexts': {}}
        for s, state in enumerate(STATES):
            tokens, length = tokenize_with_truncation(tokenizer, trip[state]['prompt'], max_length, args.device)
            hook = TrajectoryHookContext(model, target_pos=length-1, target_layers=window,
                                         d_dir=direction, mode='suppress_negative', lam=args.lam)
            pre, margin[s, 0] = capture(model, tokens, a, b, nullcontext())
            post, margin[s, 1] = capture(model, tokens, a, b, hook)
            if pre.shape != center.shape:
                raise ValueError('Baseline and fresh capture shapes disagree')
            # A late intervention cannot change any state before its first hook.
            if not np.array_equal(pre[:min(window)+1], post[:min(window)+1]):
                raise AssertionError(f'{sid}/{state}: pre-intervention states differ')
            if len(results) == resumed_count:
                noop, noop_margin = capture(model, tokens, a, b, TrajectoryHookContext(
                    model, target_pos=length-1, target_layers=window, d_dir=direction,
                    mode='suppress_negative', lam=0))
                if not np.array_equal(pre, noop) or margin[s, 0] != noop_margin:
                    raise AssertionError('Zero-dose intervention does not reproduce baseline')
            for phase, h in enumerate((pre, post)):
                hc = h.astype(np.float64) - center
                if pa is not None: values[s, phase, 0] = cosine(hc, pa-center)
                if pb is not None: values[s, phase, 1] = cosine(hc, pb-center)
                values[s, phase, 2] = values[s, phase, 0] - values[s, phase, 1]
            applied_pair[s] = hook.applied
            diag['contexts'][state] = {'tokens': length, 'edited_layers': np.flatnonzero(hook.applied).tolist(),
                                       'update_projection': hook.deltas.tolist()}
        results.append(values); margins.append(margin); ids.append(sid)
        windows.append(window); applied.append(applied_pair); diagnostics.append(diag)
        # Small checkpoint after each complete pair; no duplicated hidden-state cache.
        np.savez_compressed(outdir / 'per_pair.npz', ids=np.array(ids), alignment=np.stack(results),
                            margin=np.stack(margins), applied=np.stack(applied),
                            window_mask=np.array([[i in w for i in range(layers)] for w in windows]))
        write_json(outdir / 'checkpoint_details.json', diagnostics)
        print(f'{dataset}: {len(ids)}/{len(candidates)} {sid}, Δmargin(s−)={margin[0,1]-margin[0,0]:+.3f}', flush=True)
    if not results:
        raise RuntimeError(f'{dataset}: no valid examples')
    metadata = {'args': {k: str(v) if isinstance(v, Path) else v for k,v in vars(args).items()},
                'checkpoint_origin': json.loads(config_path.read_text()),
                'resumed_pairs': resumed_count,
                'dataset': dataset, 'cached_responses': len(responses), 'reference_pool_n': refs.n,
                'candidates': len(candidates), 'completed': len(ids), 'skipped': skipped,
                'reference_convention': 'baseline s_minus, fixed leave-one-out class means and global center; b averages available full-answer token prototypes',
                'selection': 'preexisting mean/sum/div C_recollapse intersected with cached 2k response IDs; no post-intervention selection',
                'margin_convention': 'first divergent token logits b-a at prompt readout; not full-answer accuracy',
                'input_sha256': {str(p.relative_to(ROOT)): digest(p) for p in (
                    run/'hidden_states.npz', run/'tri_responses.jsonl', traj_path,
                    ROOT/'src/ekc_trajectory_intervention.py', Path(__file__))},
                'checks': {'zero_dose_matches_baseline_first_pair_all_contexts': True,
                           'states_before_first_intervention_unchanged_all_pairs': True},
                'pairs': diagnostics}
    write_json(outdir / 'metadata.json', metadata)
    summary = summarize_plot(outdir, dataset)
    print(json.dumps(summary), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=(*DATASETS, 'all'), default='all')
    p.add_argument('--root', type=Path, default=ROOT/'nc_out')
    p.add_argument('--model_name', default='Qwen/Qwen2.5-7B-Instruct')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--torch_dtype', choices=('float16','bfloat16','float32'), default='bfloat16')
    p.add_argument('--load_n_pairs', type=int, default=6000)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--min_per_class', type=int, default=5)
    p.add_argument('--scheme', choices=('mean','sum','div'), default='mean')
    p.add_argument('--window_mode', choices=('late_recollapse_band','tau_down','tau_down_to_end','late_band'), default='late_recollapse_band')
    p.add_argument('--late_recollapse_min_frac', type=float, default=.75)
    p.add_argument('--lam', type=float, default=1.)
    p.add_argument('--max_length', type=int, default=0)
    p.add_argument('--n_pairs_max', type=int, default=0, help='0 = all eligible examples')
    p.add_argument('--plot_only', action='store_true')
    p.add_argument('--resume', action='store_true', help='Continue compatible per-pair checkpoints')
    args = p.parse_args()
    datasets = DATASETS if args.dataset == 'all' else (args.dataset,)
    if not args.plot_only:
        torch.manual_seed(args.seed)
        tokenizer = AutoTokenizer.from_pretrained(args.model_name)
        model = AutoModelForCausalLM.from_pretrained(args.model_name, torch_dtype=getattr(torch,args.torch_dtype),
                                                    device_map=args.device, attn_implementation='eager')
        model.eval()
        for dataset in datasets:
            run_dataset(args, dataset, model, tokenizer)
    else:
        for dataset in datasets:
            summarize_plot(args.root/f'qwen_{dataset}_2k'/'intervention_alignment', dataset)
    combined(args.root, datasets)

if __name__ == '__main__':
    main()
