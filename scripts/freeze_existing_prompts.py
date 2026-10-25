#!/usr/bin/env python3
"""Export existing tri-support construction unchanged, before model inference."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from compute_empirical_means import digest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=('hotpot','2wikimultihop','musique','counterfact','knowledge_conflict'), default='hotpot')
    p.add_argument('--dataset_path', help='Optional existing dataset file/cache passed to the original loader')
    p.add_argument('--dataset_config', default='distractor', help='Hotpot config or ConflictQA filename/config')
    p.add_argument('--require_count', action='store_true', help='Fail before inference if fewer than n_pairs can be constructed')
    p.add_argument('--n_pairs', type=int, default=2000)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--out_dir', type=Path, required=True)
    p.add_argument('--pilot_size', type=int, default=25)
    args = p.parse_args()
    if args.out_dir.exists() or args.n_pairs < 1 or args.pilot_size < 1:
        p.error('Use a new output directory and positive sizes')
    from multihop_data_loader import load_samples
    from tri_support_construction import build_tri_support_triplets
    raw = load_samples(args.dataset, sample_size=max(args.n_pairs*3,500), seed=args.seed,
                       dataset_path=args.dataset_path, dataset_config=args.dataset_config)
    triplets = build_tri_support_triplets(raw, seed=args.seed, drop_if_no_construction=True,
                                         require_validation_pass=False)[:args.n_pairs]
    if not triplets:
        raise ValueError('No constructed examples')
    if args.require_count and len(triplets)<args.n_pairs:
        raise ValueError(f'{args.dataset}: requested {args.n_pairs}, loaded {len(raw)} eligible sources, '
                         f'only {len(triplets)} constructed. No frozen directory written; no GPU run started.')
    ids = [str(r['id']) for r in triplets]
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate constructed IDs')
    args.out_dir.mkdir(parents=True)
    for filename, records in (('prompts.jsonl',triplets),('pilot.jsonl',triplets[:args.pilot_size])):
        (args.out_dir/filename).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records))
    root = Path(__file__).resolve().parents[1]
    metadata = dict(dataset=args.dataset, dataset_path=args.dataset_path, dataset_config=args.dataset_config,
                    seed=args.seed, requested=args.n_pairs,
                    raw_loaded=len(raw), constructed_saved=len(triplets),
                    validation_filter=False, pilot_size=min(args.pilot_size,len(triplets)),
                    note='Existing loader/constructor unchanged; construction skips retained only as aggregate attrition. Pin dataset cache for historical reproduction.',
                    source_sha256={str(path.relative_to(root)):digest(path) for path in
                                   (root/'src/multihop_data_loader.py',root/'src/tri_support_construction.py')})
    (args.out_dir/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(json.dumps(metadata,indent=2))


if __name__ == '__main__':
    main()
