"""Strict input joins shared by the new cached-state plotting paths."""
from pathlib import Path
import numpy as np

from compute_empirical_means import validate_ids

CONTEXTS = ('s_minus', 's_plus', 's_null')


def load_readouts(run_dir):
    states, ids = {}, None
    for context in CONTEXTS:
        with np.load(Path(run_dir)/'readouts'/(context+'.npz'), allow_pickle=False) as z:
            current = validate_ids(z['ids'])
            h = z['H_'+context]
            if h.ndim != 3 or len(current) != h.shape[0] or min(h.shape) < 1:
                raise ValueError('Invalid state dimensions')
            if ids is None:
                ids = current
            elif not np.array_equal(ids, current):
                raise ValueError('Context IDs must have identical order and coverage')
            if states and h.shape != next(iter(states.values())).shape:
                raise ValueError('Context state shapes differ')
            if not np.isfinite(h).all():
                raise ValueError('Nonfinite cached states: audit collection before plotting')
            if 'ok_'+context in z and not z['ok_'+context].all():
                raise ValueError('Unsuccessful cached states: audit before plotting')
            states[context] = h
    return ids, states


def load_pool(path, ids, *, statistics=False):
    keys = ['ids','class_index','class_labels','counts','min_per_class']
    if statistics:
        keys += ['sums','global_sum','n_reference']
    with np.load(path, allow_pickle=False) as z:
        pool = {key:z[key] for key in keys}
    if not np.array_equal(ids, pool['ids']):
        raise ValueError('Prototype IDs differ from baseline readout IDs')
    index = pool['class_index']
    if index.shape != (len(ids),) or np.any(index < -1) or np.any(index >= len(pool['class_labels'])):
        raise ValueError('Invalid prototype membership')
    actual = np.bincount(index[index >= 0], minlength=len(pool['counts']))
    if not np.array_equal(actual, pool['counts']):
        raise ValueError('Prototype counts disagree with membership')
    return pool


def finite_stats(values):
    values = np.asarray(values)
    values = values[np.isfinite(values)]
    return dict(n=len(values), mean=float(values.mean()) if len(values) else None,
                sem=float(values.std(ddof=1)/np.sqrt(len(values))) if len(values)>1 else None)
