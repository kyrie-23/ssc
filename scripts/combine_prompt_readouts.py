#!/usr/bin/env python3
"""Combine completed per-example readout caches without behavior/class filtering."""
import argparse
import json
from pathlib import Path

import numpy as np

from compute_empirical_means import digest


def combine(run_dir, out_dir):
    if out_dir.exists():
        raise ValueError('Choose a new output directory')
    run = json.loads((run_dir/'run.json').read_text())
    if run.get('status') != 'COMPLETE':
        raise ValueError('Collection run must be COMPLETE before aggregation')
    groups = {}
    for path in sorted(run_dir.glob('example_*/s_*/manifest.json')):
        record = json.loads(path.read_text())
        if record['status'] != 'COMPLETE':
            raise ValueError(f'Incomplete capture: {path}')
        context, sid = record['context'], str(record['id'])
        group = groups.setdefault(context, {})
        if sid in group:
            raise ValueError(f'Duplicate ID in {context}: {sid}')
        with np.load(path.parent/'prompt_readout.npz', allow_pickle=False) as cache:
            h = cache['H_'+context]
            if cache['ids'].tolist() != [sid] or h.ndim != 3 or h.shape[0] != 1 or not np.isfinite(h).all():
                raise ValueError(f'Invalid readout: {path}')
            group[sid] = h[0]
    if not groups:
        raise ValueError('No completed readouts found')
    if set(groups) != set(run['args']['contexts']):
        raise ValueError('Missing requested contexts')
    if len({tuple(group) for group in groups.values()}) != 1:
        raise ValueError('Context ID coverage/order differs; investigate incomplete collection')
    out_dir.mkdir(parents=True)
    report = {}
    for context, group in groups.items():
        h = np.stack(list(group.values()))
        target = out_dir/(context+'.npz')
        np.savez_compressed(target, ids=np.array(list(group)), **{'H_'+context:h})
        report[context] = dict(n=len(group), shape=list(h.shape),sha256=digest(target))
    (out_dir/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run_dir',type=Path,required=True)
    p.add_argument('--out_dir',type=Path,required=True)
    args=p.parse_args()
    print(json.dumps(combine(args.run_dir,args.out_dir),indent=2))


if __name__ == '__main__':
    main()
