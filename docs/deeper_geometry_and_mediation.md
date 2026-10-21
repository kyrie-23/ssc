# Explore the current suppression pilot before broadening the cohort

These are exploratory tools for the already-run example. Construction review and
multi-example confirmation remain deferred, not satisfied. No claim of general
representation preservation or dual streams follows from these scripts alone.

## A. Saved-state geometry diagnostics — CPU, no new inference

```bash
export HF_HUB_CACHE=/jumbo/yaoqingyang/benjamin/hf_cache
python scripts/diagnose_suppression_geometry.py \
  --run_dir nc_out/hotpot_2000_full_readout \
  --suppression_dir nc_out/suppression_year_v1 \
  --means_dir nc_out/hotpot_2000_full_readout/means_answer_start_v2 \
  --prototype_dir nc_out/suppression_year_prototypes_v1 \
  --bootstrap 100 \
  --out_dir nc_out/suppression_year_diagnostics_v1
```

Reuses existing token banks, baseline cache, intervention states and saved center/D.
No full-answer means are computed. This does read large arrays and two token banks,
one role at a time. Progress is printed per role and stage. Bootstrap defaults to
100 reference draws; increase if endpoint stability warrants it, not to create more
independent experimental examples.

Measures at each block output:

- Norms and cosine to the original baseline state: small angular change need not
  imply small displacement.
- Euclidean distance to the fixed target prototype.
- Total and D-perpendicular displacement divided by RMS within-class reference
  radius. This gives a descriptive scale relative to reference spread, not an NC1
  estimate or a universal threshold for preservation.
- Nearest-class-mean prediction and target-token rank over the full retained
  baseline token bank for each gold role. The query is excluded from the target
  class mean and class counts before thresholding. All conditions use the same
  retained class set. Uses raw Euclidean distance, not cosine classification.
  Different a/b role banks are not a paired semantic competition between answers.
- Paired reference bootstrap intervals for full/perpendicular cosine CHANGES.
  The same reference draw is used for all conditions. Query, center and D stay
  fixed. Intervals reflect estimated-target-mean uncertainty only, not uncertainty
  over examples, causal significance, or an equivalence test. Inspecting many
  layers also creates multiple-comparison concerns. Centers are not bootstrapped.

Files: `geometry_diagnostics.png`, `prototype_uncertainty.png`, `geometry.csv`,
`prototype_bootstrap.csv`, and `summary.json`.

Investigate, without assuming any will occur: cosine near one despite displacement
large relative to reference radius; unchanged nearest-prototype decisions despite
answer switching; target rank changing despite small cosine changes; selective
b-versus-a movement persisting outside D; effects indistinguishable from reference
uncertainty; strong changes also present in controls. The last output includes final
normalization, and reference examples may share answer-token rather than semantic
answer identity.

Aggregate NC1/NC3/NC4 still require a multi-example intervention cache. In particular,
one query's nearest-class prediction is not a new aggregate NC4 score.

## B. Final-state mediation — GPU inference

```bash
python scripts/probe_suppression_mediation.py \
  --run_dir nc_out/hotpot_2000_full_readout \
  --suppression_dir nc_out/suppression_year_v1 \
  --condition D_lambda_1 \
  --device cuda:0 \
  --out_dir nc_out/suppression_year_mediation_v1
```

Let B be the baseline final NORMALIZED state and S the suppressed final normalized
state at the last prompt position. Each is decomposed along unit D and D-perp.
The four vectors are B, S, B-perp+S-D, and S-perp+B-D. Each is patched into both a
baseline recipient run and a suppressed recipient run, giving eight conditions.

The patch is AFTER final normalization and BEFORE the output head. It is applied
once during prompt processing, not subsequent decoding. No extra normalization
is applied: the transferred final coordinates are explicit. Such mixtures can be
off the usual normalized-state manifold; record this limitation.

Each recipient recomputes and keeps its own full prompt cache. A post-normalization
readout patch does not modify K/V directly. Later generation uses that cache and
the selected first token. Thus comparing the same final vector across recipients
can expose dependence of continuation on prompt-cache differences.

Baseline and suppressed responses must reproduce the source trials. Patching each
recipient's own state must reproduce its logits/margin and full generated response.
The model revision/dtype and exact prompt tokens come from the existing collection.

IMPORTANT: because D is the output-head b-minus-a contrast, the transferred D
coordinate determines the first-token pairwise margin algebraically. Treat that
as an implementation expectation, not a discovery. Outcomes are full-vocabulary
first-token rank/winner, exact generated response, reverse loss of rescue, and
cache dependence. There are no inference-time edits to later generated positions.

Files: `results.jsonl` (incremental), `hybrid_vectors.npz`, and `summary.json`.
Check generated responses explicitly; soft matching alone does not validate them.

This is not a claim about where semantic evidence originates. It is a causal test
of mediation by final-state coordinates within this specific suppression run.
Comparable-magnitude random controls, normalization sensitivity, and multi-example
NC evaluation remain subsequent experiments.
