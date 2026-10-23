# Paired class-level NC before and after negative-D suppression

First batch: the existing baseline exclusive-soft-collapse recollapse candidates.
This is not the whole 2,000-example collection and does not yet include a baseline
flip cohort. All behavior labels remain baseline C after intervention. Construction
review is explicitly deferred; b is an inserted target, not necessarily a coherent
alternative answer. The existing prompt construction is not changed.

## 1. CPU-only cohort plan — no checkpoint or tokenizer download

```bash
python scripts/capture_suppression_batch.py \
  --run_dir nc_out/hotpot_2000_full_readout \
  --candidates nc_out/hotpot_2000_full_readout/recollapse_answer_start_v2/candidates.jsonl \
  --plan_only \
  --out_dir nc_out/suppression_batch_plan_v1
```

Uses all pilot-eligible v2 candidates (previously 102). Prints a/b token counts and
NC coverage at class-size thresholds 2, 3 and 5. At least two retained classes are
needed for each target. Inspect this before GPU inference. Optional `--max_examples`
on the planning command takes a seeded, pre-intervention subset; a small sample can
destroy NC class coverage. The plan does not select for intervention success or
throw away states based on class counts.

## 2. GPU capture — λ=1, one orthogonal control by default

```bash
export HF_HUB_CACHE=/jumbo/yaoqingyang/benjamin/hf_cache
python scripts/capture_suppression_batch.py \
  --run_dir nc_out/hotpot_2000_full_readout \
  --plan nc_out/suppression_batch_plan_v1/plan.json \
  --device cuda:0 \
  --out_dir nc_out/suppression_batch_v1
```

For each example: load its exact input manifest; verify v2 tokens and prompt boundary;
reproduce baseline greedy generation; verify zero-strength state/generation identity;
capture untreated states and suppressed states at the final prompt position across
all layers. Each example uses its frozen mean-token-peak-to-end window, starting
AFTER the peak. No prompt rebuilding or generation truncation is introduced.

Defaults: λ=1 and one random orthogonal-axis conditional-suppression control, seeded
by plan order. `--strengths 1 2`, `--random_repeats 3`, and `--early_control` expand
the conditions but increase inference cost. These controls are not magnitude matched;
their logs record actual edit magnitudes. This is a batch GPU experiment, potentially
much longer than the one-example pilot. Do not start it before checking plan coverage.

Every fully completed example saves uncompressed float32 `states.npz` and `result.json`
under `example_XXXXXX/`; results include generated IDs/text, margins, soft outcome
groups, windows and edit events. A failed example stops capture rather than silently
changing the cohort. Resume with the same command plus `--resume`; configuration,
script version, plan and checkpoint hashes must match. No completed example is rerun.

After completion, aggregate `states.npz`, `weights.npz`, `responses.jsonl`, `plan.json`
and `status.json` are written. Weights contain only the output-head rows needed by
this batch; CPU NC needs no checkpoint download. Groups and gold token labels are
fixed, even if the response becomes b or other. No post-success subgroup filtering.

## 3. CPU paired NC suite

```bash
python scripts/plot_suppression_batch_nc.py \
  --batch_dir nc_out/suppression_batch_v1 \
  --source_run nc_out/hotpot_2000_full_readout \
  --min_per_class 2 --n_shuffles 1 \
  --out_dir nc_out/suppression_batch_nc_v1
```

Uses the existing `get_nc.py` formulas without modification: fourth-power CDNV,
VCI, NC2 norm/ETF/kernel metrics, NC3 duality/cosine, and NC4 classifier/NCC agreement.
This can be CPU-intensive because the full suite includes layerwise SVDs. The optional
source-run argument adds untreated s+ and s-null states for the SAME IDs as reference
curves. Those context differences are not effects of the s-minus intervention.

For each target independently, select baseline gold-token classes meeting the count
threshold, then use identical IDs/classes in all conditions. Class means are recomputed
per condition; these are actual class-level NC estimates, not fixed-prototype cosine.
No old means bank is needed. The a/b target cohorts may differ after their respective
class filters; differences between targets are not automatically paired comparisons.

Use the same label-shuffle permutations across layers and conditions. Dotted curves
show baseline and D-condition shuffled means; other shuffled values remain in CSVs.
One shuffle is descriptive, not an inferential null distribution. NC4 is the original
restricted-class, in-cohort agreement, not full-vocabulary accuracy or held-out NCC.

Additional components report equally class-weighted within-class squared spread,
pairwise squared class separation, mean state norm, mean shift, per-example movement,
and changes in pairwise geometry. These are auxiliary diagnostics, not replacements
for the original NC definitions. Centering for Gram shape removes translation, so
mean shift is reported separately. Normalized Gram change removes overall scale;
raw Gram and pairwise-distance changes remain available in CSV. Rigid rotation can
preserve internal distances while changing output-head alignment.

Files per target: `nc_a.png` / `nc_b.png` full dashboards; `nc_*_changes.png` absolute
values and paired differences; `geometry_*.png` structural diagnostics; `nc_*.csv`
all real/shuffled metric values; cohort archives; `summary.json` coverage and hashes.
If fewer than two classes survive, the target is explicitly marked not estimable.
There are no uncertainty intervals for aggregate NC yet. Norm sensitivity of
fourth-power CDNV remains a limitation; do not interpret a decrease alone as tighter
classes. Output switching toward b is context-following, not factual correction.

## 4. Exploratory split by post-suppression answer — CPU, no new inference

Check class coverage first (does not load hidden-state arrays or run NC):

```bash
python scripts/plot_suppression_outcomes.py \
  --batch_dir nc_out/suppression_batch_v1 \
  --condition D_lambda_1 --min_per_class 2 --coverage_only \
  --out_dir nc_out/suppression_outcome_coverage_v1
```

Then compute the same suite within each estimable subgroup:

```bash
python scripts/plot_suppression_outcomes.py \
  --batch_dir nc_out/suppression_batch_v1 \
  --condition D_lambda_1 --min_per_class 2 --n_shuffles 1 \
  --out_dir nc_out/suppression_outcomes_v1
```

All inputs are baseline C. `switched` means the selected intervention's saved soft
label is F_N, `stayed_collapsed` means C, and `other` means O (both/neither matches).
Join responses by ID, verify baseline C, and keep the SAME subgroup IDs across every
captured condition. Labels are read from saved batch outcomes, with no new matching
convention. Other intervention/control curves use the subgroup defined by the selected
condition, not subgroups reselected for each curve.

Reports include raw subgroup sizes, complete per-token counts, retained counts and
classes for a/b separately. Each class needs at least two members WITHIN the subgroup;
each target needs at least two retained classes. Insufficient groups are explicitly
marked not estimable; thresholds are not silently relaxed. Nothing is removed from
the parent aggregate batch analysis. Coverage-only and full runs need different new
output directories.

The output contains subgroup dashboards/CSVs under `switched/`, `stayed_collapsed/`,
and `other/` when estimable, plus `outcome_changes_a.png` and `outcome_changes_b.png`
comparing treated-minus-baseline curves, and a top-level coverage summary. No checkpoint,
fixed means bank, source context cache, or GPU run is needed.

These are descriptive POST-treatment subgroups, not estimates of causal differences
between populations. Token composition and class counts can differ between groups;
delta curves do not remove that confound. Tiny class means, in-cohort NC4, a single
shuffle and absence of uncertainty bands limit inference. If either subgroup lacks
coverage, report that outcome rather than interpreting a missing curve as zero change.
