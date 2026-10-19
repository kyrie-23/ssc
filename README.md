# Evidence-Knowledge Competition in Language Models

For standalone empirical class means from cached states (first-divergent-token
and complete-answer classes), see [the empirical means guide](docs/empirical_means.md).
For standalone s-minus flip/collapse labels with soft or a-div-token collapse
matching, see [the behavioral filtering guide](docs/behavioral_filtering.md).
For generation followed by final-prompt state extraction from identical tokenized
inputs, see [the capture guide](docs/generation_capture.md).
For a cleaning audit that preserves prompt construction and reports explicit
exclusions/review flags, see [the cleaning guide](docs/cleaning_audit.md).
For a complete 25-pair pilot and 2,000-pair collection workflow, see
[the GPU command list](docs/run_commands.md).
For the NC suite with shuffled-label controls and behavior-split empirical
cosine plots on the new caches, see [cached plotting](docs/cached_plots.md).
For the one-example component-interchange discovery experiment, see
[the causal pilot guide](docs/single_example_causal_pilot.md).

Code for reproducing the experiments in
**"Knowing Without Saying: How Contextual Evidence Survives but Fails to Surface in Transformers"**.

## Overview

This codebase implements the **Evidence-Knowledge Competition (EKC)** framework
for analyzing how language models balance parametric knowledge against contextual
evidence across layers. The key experiments are:

| Experiment | Script | Description |
|---|---|---|
| **EKC Trajectories** | `ekc_trajectory_analysis.py` | Layer-wise E, K, R curves and group classification |
| **Logit Lens & Linear Margin Lens** | `ekc_tuned_lens.py` | Naive logit lens, translation probe, and Ridge-regression margin probe |
| **Causal Intervention** | `ekc_trajectory_intervention.py` | Directional residual-stream suppression at the evidence peak |
| **Bridging & Dose-Response** | `ekc_bridging_dose.py` | cos(V, D) alignment and λ-sweep across D/V/V+D axes |
| **Evidence Direction** | `ekc_evidence_direction.py` | Causal evidence direction via s⁻ vs s⁰ contrast |

## Setup

```bash
pip install -r requirements.txt
```

Models used (downloaded automatically via HuggingFace):
- `Qwen/Qwen2.5-7B-Instruct`
- `meta-llama/Llama-3.1-8B-Instruct`
- `mistralai/Mistral-7B-Instruct-v0.3`

Datasets (downloaded automatically):
- HotpotQA (`hotpot_qa/distractor`)
- 2WikiMultihopQA (`framolfese/2WikiMultihopQA`)
- MuSiQue (`bdsaglam/musique`)

## Reproducing Results

### Step 0: Tri-Support Construction + EKC Matrix

```bash
# Constructs s+/s-/s0 prompts and computes per-layer EKC signals
cd src
bash ../sh/run_pipeline.sh 0 1 2   # GPU IDs for qwen/llama/mistral
```

### Step 1: Logit Lens + Linear Margin Lens

```bash
# Per-layer naive logit lens, translation probe, and Ridge margin probe
bash ../sh/run_tuned_lens.sh 0 1 2
```

### Step 2: Causal Intervention

```bash
# Directional suppression at the evidence peak
bash ../sh/run_intervention.sh 0 1 2
```

### Step 3: Bridging + Dose-Response

```bash
# cos(V,D) alignment and λ-sweep (D/V/V+D axes)
bash ../sh/run_bridging_dose.sh 0 1 2
```

### Step 4: Evidence Direction (Causal)

```bash
# V_l^ev = mean(h^{s-} - h^{s0}) and dose-response with causal axis
bash ../sh/run_evidence_direction.sh 0 1 2
```


## Fixed-prototype suppression experiment (2k runs)

```bash
.venv/bin/python -u scripts/get_intervention_alignment.py --dataset all --device cuda:0
# Regenerate figures without loading the model:
.venv/bin/python scripts/get_intervention_alignment.py --dataset all --plot_only
```

This pipeline imports the original `src/ekc_trajectory_intervention.py` hook
without changing it. It applies the same baseline-selected late-recollapse
window and direction independently to s− (conflicting context), s+ (correct
context), and s0 (answer-redacted context). Both untreated and treated forwards
are captured fresh for each example. Selection uses existing `C_recollapse`
trajectory labels intersected with the filtered response IDs in each 2k run;
“2k” names the original run size, not the number of intervention examples.

References use cached baseline s− states and exact cached answer labels. A query's
own cached state is excluded from its class means and global center; those
references remain fixed for all six conditions. Classes need at least five
remaining members. The b reference averages available prototypes for the full
counter-answer tokenization, matching the earlier alignment convention. Missing
classes produce missing scores, never zeros; CSV counts and per-pair metadata
report coverage. These are prototype-alignment metrics, not class-based NC1.
The last hidden-state index includes the model's final normalization.

Each `nc_out/qwen_<dataset>_2k/intervention_alignment/` contains:

- `baseline_references.npz`: fixed baseline sufficient statistics and pool IDs.
- `per_pair.npz`: paired alignment scores, final token margins, and edit masks.
- `per_layer.csv`: condition means/SEM and paired changes with valid counts.
- `metadata.json`: configuration, input hashes, exclusions, coverage, and checks.
- `summary.json` and `curves.png`: numerical and visual summaries.

The combined plot is `nc_out/fig_prior_suppression_intervention_2k.png`.
Solid lines show suppression; dashed lines show baseline. Bands show ±1 SEM.
Final b−a margins are first-divergent-token readouts at the prompt, not decoded
answer accuracy (especially when candidates share a token prefix). Distance
changes to each untreated s+/s0 reference are descriptive paired measurements;
they do not by themselves establish mechanistic specificity.

For an overnight run on GPUs 0 and 1, use `bash sh/run_intervention_2k.sh`
inside tmux. It resumes completed pairs, runs Hotpot alongside the other two
datasets, generates the combined figure, and records `RUNNING`, `FAILED`, or
`COMPLETE` in `logs/intervention_2k_status.txt`. Per-dataset logs are
`logs/intervention_alignment_{hotpot,2wiki,musique}_2k.log`.
The resume configuration is checked against `checkpoint_config.json`; per-pair
hook details are checkpointed separately. The migrated first 17 Hotpot pairs
retain their scores and edit masks but lack detailed update projections.

## Response-stratified gold-target alignment (revised experiment)

Run `bash sh/run_target_alignment_2k.sh` inside tmux to produce both the
baseline decomposition and the paired suppression comparison for all three 2k
runs. Status is recorded in `logs/target_alignment_2k_status.txt`.
Use `scripts/get_target_alignment.py --dataset all --baseline_only` for cached
baseline analysis alone, or `--plot_only` to regenerate both combined figures.

The prior-answer prototype is unchanged: classes use gold `a_div`. Two separate
b-side reference pools both retain gold `b_div` class identities:

- `exact_b`: normalized exact match to b under baseline s−, excluding soft a matches.
- `other`: nonempty baseline s− responses matching neither a nor b using the
  repository's soft matching rule. Empty, a, ambiguous, and verbose-b responses
  do not enter this pool. This is an operational response category, not a claim
  that every unmatched response is a meaningful alternative answer.

The generated response never replaces the gold token label. Both b targets use
the earlier full-b-token averaging convention over available token-class means.
Each reference uses cached baseline s− states, five remaining class members,
and fixed leave-one-out means/centering. Pool membership is never recomputed
under intervention. The PI's suppression hooks and direction remain unchanged.

The baseline experiment scores cached states in all three contexts and reports
C/F_N/O groups; its main figure shows all behavioral collapse cases. The
intervention experiment retains the baseline-selected C_recollapse cohort and
captures each context before/after suppression. The two cohorts are identified
separately. Five panels report alignment to a, b from b-output examples, b from
other-output examples, and each corresponding a−b gap. These are empirical
prototype cosines, not raw-unembedding NC3 or standalone NC4 classification
accuracy. Counts on every panel identify missing-reference coverage.

Outputs:

- `nc_out/fig_target_alignment_2k.png`: baseline decomposition.
- `nc_out/fig_target_suppression_2k.png`: paired suppression comparison.
- `nc_out/qwen_<dataset>_2k/target_alignment/`: baseline per-example scores,
  group-wise CSV, provenance/pool counts, and figure.
- `nc_out/qwen_<dataset>_2k/intervention_target_alignment/`: fixed reference
  statistics, paired scores, checkpoints, CSV, metadata, and figure.

The earlier pooled-b experiment is retained separately for comparison.

`python scripts/plot_target_alignment.py` regenerates explicit group/context
figures. Baseline rows alternate **FLIP (F_N)** and **COLLAPSE (C)** for each
dataset; columns are s−, s+, and s0. Every panel directly overlays the a target
(blue) and b target (orange) on the same matched examples. The exact-b and
neither-response reference pools have separate figures:

- `fig_target_alignment_matched_2k.png`: baseline, exact-b reference pool.
- `fig_target_alignment_matched_other_2k.png`: baseline, neither-response pool.
- `fig_target_suppression_matched_2k.png`: suppression, exact-b pool.
- `fig_target_suppression_matched_other_2k.png`: suppression, neither pool.

Suppression figures explicitly say **RECOLLAPSE ONLY**; no flip suppression
states were captured for this experiment. Their dashed lines show baseline and
solid lines show −D. Matching IDs and group totals are saved in the JSON beside
each figure. Counts require both targets across every displayed transformer
state, context, and phase; the zero-norm embedding entry is excluded. The
shaded endpoint marks the final block plus final normalization. The original
five-panel figures remain per-target coverage/gap diagnostics.
