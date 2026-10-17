#!/usr/bin/env python3
"""Explicit behavior-group / context / target plots from saved alignment scores."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ('hotpot', '2wikimultihop', 'musique')
DATASET_NAMES = ('HotpotQA', '2WikiMultihopQA', 'MuSiQue')
CONTEXTS = ('s⁻ | Wrong context: supplies b', 's⁺ | Correct context: supplies a',
            's₀ | Redacted context: supplies neither')
TARGET_COLORS = ('#2864B4', '#D87516')


def draw_panel(ax, cohort, target, baseline):
    """cohort has shape (examples, phases, metrics, depth)."""
    count = len(cohort)
    layers = np.arange(1, cohort.shape[-1])
    if not count:
        ax.text(.5, .5, 'Not estimable\nNo examples with both prototypes',
                ha='center', va='center', transform=ax.transAxes, color='#555555')
    else:
        for color, metric in zip(TARGET_COLORS, (0, target)):
            for phase in range(cohort.shape[1]):
                x = cohort[:, phase, metric, 1:]
                mean = x.mean(0)
                sem = x.std(0, ddof=1)/np.sqrt(count) if count > 1 else np.zeros_like(mean)
                ax.plot(layers, mean, color=color, lw=1.8,
                        ls='-' if baseline or phase else '--')
                if count > 1:
                    ax.fill_between(layers, mean-sem, mean+sem, color=color, alpha=.1)
    ax.axhline(0, color='black', lw=.7, alpha=.3)
    # Last entry includes the final block AND final normalization.
    ax.axvspan(layers[-1]-.35, layers[-1]+.35, color='#999999', alpha=.12)
    ax.set_xlim(1, layers[-1]+.4)
    ax.grid(alpha=.16)
    ax.set_xlabel('Depth (last point includes final normalization)', fontsize=9)


def plot(root, experiment):
    baseline = experiment == 'baseline'
    groups = (('F_N', 'FLIP'), ('C', 'COLLAPSE')) if baseline else ((None, 'RECOLLAPSE ONLY'),)
    for target, branch, branch_text in (
            (1, 'b_output', 'EXACT-b responses'),
            (2, 'other_output', 'NEITHER-a-nor-b responses')):
        nrows = len(DATASETS)*len(groups)
        fig, axes = plt.subplots(nrows, 3, figsize=(16, 3.05*nrows+2.1), squeeze=False)
        report = {'experiment': experiment, 'b_reference_pool': branch,
                  'matching': 'same examples for both targets and all contexts/phases, finite at every transformer state',
                  'datasets': {}}
        for ds_index, (dataset, display) in enumerate(zip(DATASETS, DATASET_NAMES)):
            directory = root/f'qwen_{dataset}_2k'/('target_alignment' if baseline else 'intervention_target_alignment')
            with np.load(directory/('per_example.npz' if baseline else 'per_pair.npz')) as z:
                values_all, ids_all = z['alignment'], z['ids']
                labels = z['groups'] if baseline else None
            report['datasets'][dataset] = {}
            ds_limits = []
            for group_index, (group, name) in enumerate(groups):
                row = ds_index*len(groups)+group_index
                keep = labels == group if baseline else np.ones(len(ids_all), bool)
                values, ids = values_all[keep], ids_all[keep]
                # Embedding entry has zero centered norm because the final token is shared.
                valid = np.isfinite(values[:, :, :, [0, target], 1:]).all(axis=(1,2,3,4))
                cohort = values[valid]
                report['datasets'][dataset][group or 'C_recollapse'] = {
                    'group_total': len(ids), 'matched_n': int(valid.sum()), 'ids': ids[valid].tolist()}
                for state, ax in enumerate(axes[row]):
                    draw_panel(ax, cohort[:, state], target, baseline)
                    ax.set_title(f'{display} · {name}\n{CONTEXTS[state]}\n'
                                 f'Matched n={int(valid.sum())} / {len(ids)} group examples', fontsize=10,
                                 color='#493371' if group == 'F_N' else '#333333')
                    if valid.any(): ds_limits.append(ax.get_ylim())
                    if state == 0:
                        ax.set_ylabel('Alignment to answer prototype\n(centered cosine)', fontsize=10)
                # Same limits for both groups and all contexts within a dataset.
            ds_axes = axes[ds_index*len(groups):(ds_index+1)*len(groups)].ravel()
            limits = ds_limits or [(-.1, .1)]
            for ax in ds_axes:
                ax.set_ylim(min(v[0] for v in limits), max(v[1] for v in limits))
        title = 'BASELINE ALIGNMENT: FLIP vs COLLAPSE' if baseline else '−D SUPPRESSION ALIGNMENT: RECOLLAPSE ONLY'
        explanation = ('FLIP: follows b under s⁻ (F_N also requires neither answer under s₀). '
                       'COLLAPSE: returns a under s⁻. Both require a under s⁺.' if baseline else
                       'Paired baseline/−D runs on the previously selected recollapse subset. '
                       'Flip cases were NOT run in this suppression experiment.')
        fig.suptitle(title+'\n'+f'b-reference contributors: baseline s⁻ {branch_text}',
                     fontsize=16, fontweight='bold', y=.99)
        handles = [Line2D([0],[0],color=TARGET_COLORS[0],lw=2,label='a target: original-answer prototype M[a]'),
                   Line2D([0],[0],color=TARGET_COLORS[1],lw=2,label='b target: supplied wrong-answer prototype M[b]')]
        if not baseline:
            handles.extend([Line2D([0],[0],color='black',ls='--',label='Untreated baseline'),
                            Line2D([0],[0],color='black',ls='-',label='−D suppression')])
        fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5,.945), ncol=2, frameon=False, fontsize=11)
        fig.text(.5,.025, explanation+'\n'
                 'The b-reference pool defines prototype contributors, NOT the plotted behavior group. '
                 'Both prototypes retain GOLD answer-token labels.\n'
                 'Fixed leave-one-out references; shaded bands ±1 SEM; n is shared by both target curves. '
                 'Gray endpoint band marks the final block + final normalization.',
                 ha='center', va='bottom', fontsize=9)
        fig.subplots_adjust(left=.075, right=.985, bottom=.09, top=.90 if baseline else .83, hspace=.95, wspace=.20)
        stem = 'fig_target_alignment_matched_2k' if baseline else 'fig_target_suppression_matched_2k'
        if branch == 'other_output': stem = stem.replace('_2k','_other_2k')
        path = root/(stem+'.png')
        fig.savefig(path,dpi=180)
        plt.close(fig)
        (root/(stem+'.json')).write_text(json.dumps(report,indent=2)+'\n')
        print('Wrote',path)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=ROOT/'nc_out')
    p.add_argument('--experiment',choices=('baseline','suppression','both'),default='both')
    args=p.parse_args()
    for experiment in (('baseline','suppression') if args.experiment=='both' else (args.experiment,)):
        plot(args.root,experiment)
