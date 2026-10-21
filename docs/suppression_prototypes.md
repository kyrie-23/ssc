# Compare saved suppression states with fixed token prototypes

This is a CPU postprocessing step; it never loads a model or runs generation.
Use the corrected v2 token means and a completed `suppress_recollapse_example.py`
run. It reads only the s-minus collection cache, prototype banks, and intervention
states. Existing outputs are never overwritten.

If the means have not yet been rebuilt, first run:

```bash
export HF_HUB_CACHE=/jumbo/yaoqingyang/benjamin/hf_cache
python scripts/compute_empirical_means.py \
  --states nc_out/hotpot_2000_full_readout/readouts/s_minus.npz \
  --answers nc_out/hotpot_2000_full_readout/responses.jsonl \
  --state s_minus --definition both --min_per_class 2 \
  --tokenizer Qwen/Qwen2.5-7B-Instruct \
  --tokenizer_revision a09a35458c702b33eeacc393d103063234e8bc28 \
  --out_dir nc_out/hotpot_2000_full_readout/means_answer_start_v2
```

Reuse that means directory if it already exists and is v2; do not rerun this
command over an existing output directory. Then:

```bash
python scripts/plot_suppression_prototypes.py \
  --run_dir nc_out/hotpot_2000_full_readout \
  --suppression_dir nc_out/suppression_year_v1 \
  --means_dir nc_out/hotpot_2000_full_readout/means_answer_start_v2 \
  --model_name Qwen/Qwen2.5-7B-Instruct \
  --out_dir nc_out/suppression_year_prototypes_v1
```

The optional model-name argument reads the cached output-head rows to construct D
for a perpendicular-space diagnostic; missing head shards may be downloaded. Use
`--model_dir` for a matching local checkpoint, or omit both options to analyze only
full-space alignment without reading any checkpoint. No normalization weights
are needed: this analysis compares raw stored states and raw empirical means.

For each gold side, form a layerwise reference mean over baseline s-minus states
sharing that side's divergent token. Exclude the query's ORIGINAL cached state from
its class mean. Exclude that query from the common center too: the mean over the
intersection of valid gold-a/b references. Both means and center stay fixed across
baseline, real interventions and control conditions. Default minimum is two
remaining reference examples; missing prototypes are reported explicitly.

For the Ali example, these targets are the a-role token '1' and b-role token '2'.
They pool other questions with those tokens, not only the exact years 1942/2009.
Reference labels are gold identities, not observed evidence-following responses,
and the pool has not been semantically validated. Similarity changes are therefore
answer-token geometry, not direct proof of semantic knowledge or evidence uptake.

The plot shows centered cosine to each fixed prototype and its paired difference
from untreated baseline at every block output. With D available, additional rows
project BOTH centered query and prototype through I-DD^T before cosine. This removes
the direct D coordinate from the measurement, not downstream consequences of D edits.
The final point already includes final normalization. There is no significance
test or uncertainty band for a single query. Small changes do not by themselves
establish preservation; this is a descriptive pilot requiring multiple examples.

Files: `prototype_alignment.png`, `alignment.csv`, `fixed_references.npz`, and
`summary.json` with hashes, after-LOO counts and cache/rerun discrepancy. If both
classes lack sufficient references, only the summary is written. No NC1, NC3 or
NC4 aggregate estimate is computed from this single example.
