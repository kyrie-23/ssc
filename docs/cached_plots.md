# NC and behavior-split alignment from the new collection

These are separate measurements. NC3/NC4 below retain the original output-head
definitions. Behavior alignment uses empirical hidden-state means and is not NC4.
Neither command runs model inference or reconstructs prompts.

All paths in the commands are relative to the repository root. Every generated
file is saved inside the explicit `--out_dir`; inputs are read-only. Parent
directories are created, but an existing output directory is rejected before
any output is overwritten. Use a new suffix (for example `_v2`) when rerunning.
With the commands below, the main figures are:

- `nc_out/hotpot_2000_full_readout/plots_nc_v1/nc_a.png`
- `nc_out/hotpot_2000_full_readout/plots_nc_v1/nc_b.png`
- `nc_out/hotpot_2000_full_readout/plots_cosine_token_soft_v1/alignment.png`

Each output folder also contains its own `summary.json`; the two summaries do
not collide. Plot artifacts remain under the existing git-ignored `nc_out/`.

## Original NC suite for a_div and b_div

Install the optional original NC library (pinned version):

```bash
python -m pip install -r requirements-nc.txt
```

Resolve the matching Qwen checkpoint through the Hugging Face cache (downloads
the needed output-head shard if absent):

```bash
python scripts/plot_cached_nc.py \
  --run_dir nc_out/hotpot_2000_full_readout \
  --model_name Qwen/Qwen2.5-7B-Instruct \
  --min_per_class 5 --n_shuffles 1 --seed 42 \
  --out_dir nc_out/hotpot_2000_full_readout/plots_nc_v1
```

Use `--revision` if collection used a pinned revision. This performs no model
inference, but a missing head shard can require a substantial download.
Alternatively replace `--model_name ...` with `--model_dir` and a REAL local
checkpoint directory; `/path/to/...` is only a placeholder.
Use the checkpoint actually used for collection. The existing code's server
default was `/jumbo/yaoqingyang/ckpts/Qwen2.5-7B-Instruct`; verify its identity
before using it. Only requested `lm_head.weight` rows are loaded from safetensors,
not the full model. Alternatively, `--weights_npz` accepts `token_ids` and
`weights` arrays. Checkpoint loading currently follows the existing un-tied
lm_head reader; other architectures may require a different weight loader.

Outputs: `nc_a.png`, `nc_b.png`, all real/null metrics in `nc_a.csv`/`nc_b.csv`,
reproducible shuffled labels, classifier-row caches, and a coverage/provenance
summary. Solid curves are real labels; dotted curves are shuffled labels (mean
across permutations if `--n_shuffles` exceeds one). The SAME permutation is used
across layers and contexts for each shuffle. Label counts, states and classifier
rows remain fixed; prompts/questions are never shuffled. One permutation matches
the historical baseline design but is not a statistical significance test.

Class identities come from the new token pools. All behaviors enter aggregate
NC. Minimum size is TOTAL class count, as in the old NC code, not remaining LOO
count. All three contexts use the same IDs for each target. a and b may have
different retained cohorts; their counts and IDs are saved. NC class statistics
are recomputed within EACH context, unlike fixed-reference cosine below.

Metrics reuse `get_nc.py` without formula changes: NC1 CDNV, VCI, mean-norm
variance, ETF error, log-kernel variance, duality error, NC4 agreement, and NC3
cosine. The last state may include final normalization. Undefined embedding-stage
metrics remain nonfinite/missing; they are never replaced by zeros. Changing input
chat formatting from historical runs means these are a fresh measurement, not a
guaranteed numerical reproduction of old plots. Large reference dimensions can
make VCI/SVD slow on CPU; limit BLAS threads appropriately for your machine.

## Empirical-prototype cosine split by behavior

```bash
python scripts/plot_behavior_alignment.py \
  --run_dir nc_out/hotpot_2000_full_readout \
  --definition token --rule soft --centering none \
  --out_dir nc_out/hotpot_2000_full_readout/plots_cosine_token_soft_v1
```

The script reads `cleaning/audited.jsonl`, respects its per-rule eligibility,
and uses fixed baseline s-minus reference means for all contexts. It does not
recompute or alter behavior labels. `--rule token` uses token-collapse labels;
b remains soft-matched. `--audit` and `--means_dir` accept alternative artifacts.

`alignment.png` has flip/collapse rows and three pairs of context panels. Each
pair shows cosine to M[a]/M[b] and b−a. Both targets use the SAME examples across
every context and plotted transformer state. References exclude the query's
ORIGINAL s-minus state before checking minimum count. The exploratory default is
two remaining references (three original members). The plotting default overrides
older artifact thresholds of five without changing the saved files; all class
sums and counts were retained. Set `--min_per_class 5` for the stricter comparison.
Both saved and effective thresholds are reported. Reference pools remain separate gold-a/gold-b pools from the
unfiltered s-minus collection, not pure context-independent answer embeddings.

Outputs also include `summary.json` (behavior totals, reference coverage and
matched IDs), `per_example.npz` (all scores/counts, including ineligible cases),
and `per_layer.csv`. Bands are ±1 SEM across examples, not inferential confidence
intervals; no significance claims are computed. Embedding-stage scores remain
in data but are omitted from curves/finite-coverage matching. Zero-norm target
scores are missing, never zero-filled. Empty cohorts are explicitly marked.

Raw cosine is default. Use `--centering reference` for a sensitivity plot:
subtract a common layerwise baseline reference mean from query and targets,
excluding the query. Centering is estimated from the intersection of valid a/b
reference members, never a behavior-specific subset. Raw cosine may reflect
shared residual-stream components as well as answer-specific differences.

For complete-answer prototypes at a smaller threshold, no GPU work is needed:

```bash
python scripts/plot_behavior_alignment.py \
  --run_dir nc_out/hotpot_2000_full_readout \
  --definition answer --rule soft --min_per_class 2 --centering none \
  --out_dir nc_out/hotpot_2000_full_readout/plots_cosine_answer_min2_v1
```

Always inspect matched counts before interpreting a curve; methods/thresholds
can select different examples. Plotters require new output directories.

## Locate divergence by layer without recomputing scores

Existing cosine plots already use layer depth on the x-axis. Updated plots label
every integer layer and shade the final output, which also includes final norm.
New cosine runs also produce a `layer_diagnostics/` subdirectory. To replot your
EXISTING centered result without reading large reference caches or rescoring:

```bash
python scripts/plot_layer_diagnostics.py \
  --scores_dir nc_out/hotpot_2000_full_readout/plots_cosine_token_soft_centered_v1 \
  --out_dir nc_out/hotpot_2000_full_readout/plots_centered_layers_v1
```

This reads only the saved `per_example.npz` and optional summary. Outputs:

- `empirical_a_layers.png` and `empirical_b_layers.png`: the SAME layout as
  behavior-split NC figures (groups overlaid, contexts in columns, layerwise
  changes below), but tracking per-example cosine to fixed empirical M[a] and
  M[b]. For token-class input these are first-divergent-token prototypes; they
  are NOT output-head vectors. Saved centering and matched cohort are preserved.

- `layer_gaps.png`: flip/collapse gap curves overlaid, plus change in b−a gap
  between successive layers, for each context.
- `target_layer_changes.png`: changes in a and b alignment separately, split
  by group/context. This distinguishes stronger a alignment from weaker b.
- `context_contrasts.png`: paired `(b−a)_s− − (b−a)_s+` and
  `(b−a)_s− − (b−a)_s₀`, plus their layerwise changes. A pattern common to all
  contexts cancels; the same examples contribute to each paired difference.
- `layer_diagnostics.csv` and `.json`: numerical summaries, counts, IDs,
  score-file hash and indexing conventions.

Layer ℓ means the returned output after block ℓ. A change at ℓ is alignment(ℓ)
minus alignment(ℓ−1); the first reported transition is layer 1 → 2. The embedding
entry is omitted. These differences localize observed changes descriptively;
they do not establish causal attribution or statistical onset. The final entry
combines the last transformer block and final normalization, which cannot be
separated using these cached scores. Bands remain ±1 SEM across examples.

For your centered minimum-two scores, use:

```bash
python scripts/plot_layer_diagnostics.py \
  --scores_dir nc_out/hotpot_2000_full_readout/plots_cosine_centered_min2_v1 \
  --out_dir nc_out/hotpot_2000_full_readout/plots_empirical_targets_min2_v1
```

No model loading, large reference-cache reading, or score recomputation is
needed. Both target figures use the SAME joint-coverage examples. These counts
can differ from the NC figures, which recompute statistics within shared classes
in each behavior group rather than using fixed full-pool leave-one-out references.
There is no shuffled-reference baseline added by this replot command.

## NC metrics split by flip/collapse, with layer changes

This is a NEW calculation from cached states, not a replacement y-axis on the
cosine plot. NC metrics summarize whole sets, so class means and geometric
statistics are recomputed WITHIN each behavior group and context. NC3/NC4 use
the original output-head weights, not the fixed full-pool empirical prototypes.

```bash
python scripts/plot_behavior_nc.py \
  --run_dir nc_out/hotpot_2000_full_readout \
  --model_name Qwen/Qwen2.5-7B-Instruct \
  --rule soft --min_per_class 2 --n_shuffles 1 \
  --out_dir nc_out/hotpot_2000_full_readout/plots_behavior_nc_min2_v1
```

For each a_div/b_div definition, keep ONLY classes with at least the requested
count in BOTH behavior groups. At least two shared classes are required. The
summary reports the prefilter behavior totals, all observed token counts, shared
classes, retained counts and IDs. The exploratory default is two per class per
group; singleton classes remain excluded. Compare with `--min_per_class 3` or 5
in different output directories. This is a TOTAL within-group class count, not
leave-one-out: aggregate NC estimates class centers from the same cohort.

The class identities are identical between flip and collapse for each target;
their class counts/proportions need not be equal. a and b analyses can retain
different examples/classes, so do not interpret their metric differences as
paired individual-example alignment. This analysis does not use the cosine
plot's 93/14 matched subset; it starts with the audit's eligible behavior groups.

Outputs for EACH target:

- `nc_a.csv` / `nc_b.csv`: full original metric suite, real and shuffled labels,
  both groups, all three contexts and layers (embedding entry excluded).
- Four `nc_a_<metric>_layers.png` figures (and four corresponding b figures):
  NC1 CDNV, NC3 duality error, NC3 output-head cosine, and NC4 agreement. Each
  overlays flip/collapse levels and successive-layer changes across contexts.
- `nc_a_layer_changes.csv` / `nc_b_layer_changes.csv`, cohort/label archives,
  extracted classifier rows, and `summary.json` with explicit non-estimable status.

Shuffling preserves class sizes within each behavior cohort, with the same
permutation across layers/contexts. Dotted curves are the shuffle mean. No SEM
bands are attached: these are aggregate geometric statistics, not means of
independent per-example NC values. Context panels share scales but are not paired
per-example contrasts. Changes localize the observed curve, not causal effects;
the final returned state still combines the last block and final normalization.

This CPU calculation can be slower than aggregate NC because it repeats the
suite for both behavior groups. No new GPU inference is required. Reference
coverage may be insufficient even though the behavioral groups are large; inspect
`summary.json` first if figures are absent.

## Overlay a_div and b_div NC3 within each behavior group

Replot existing behavior-NC CSVs without inference or NC recomputation:

```bash
python scripts/plot_nc3_target_overlay.py \
  --nc_dir nc_out/hotpot_2000_full_readout/plots_behavior_nc_min2_v1 \
  --out_dir nc_out/hotpot_2000_full_readout/plots_nc3_target_overlay_v1
```

`nc3_targets.png` has flip/collapse rows, context columns, and a_div/b_div curves
overlaid per panel. `nc3_target_changes.png` shows successive-layer changes.
Solid lines use real labels; dotted lines use the mean shuffled-label value.
The default is NC3 output-head mean cosine; `--metric nc3_dual_error` plots the
other NC3 measure in a separate output directory. These are not empirical-query
prototype cosines. Per-target n and K are shown in every legend and the summary.

Use the ACTUAL directory containing your saved `nc_a.csv` and `nc_b.csv`; if you
ran the `_v2` command, replace `_v1` accordingly. Original target-specific cohorts
are preserved. Because a/b cohorts/classes can differ, the overlay is descriptive
and does not establish competition within the same examples. No a−b subtraction
or paired uncertainty is calculated.
