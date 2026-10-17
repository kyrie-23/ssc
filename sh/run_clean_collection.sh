#!/usr/bin/env bash
# From the repository root: bash sh/run_clean_collection.sh pilot|full
set -euo pipefail

PHASE="${1:-pilot}"
if [[ "$PHASE" != pilot && "$PHASE" != full ]]; then
  echo 'Usage: bash sh/run_clean_collection.sh pilot|full' >&2
  exit 2
fi
PY="${PY:-python}"
DS="${DS:-hotpot}"
N="${N:-2000}"
SEED="${SEED:-42}"
MODEL="${MODEL:-Qwen/Qwen2.5-7B-Instruct}"
DEVICE="${DEVICE:-cuda:0}"
FROZEN="${FROZEN:-nc_out/frozen_${DS}_${N}_seed${SEED}}"
RUN="${RUN:-nc_out/${DS}_${N}_${PHASE}_readout}"

# Freeze the complete sample first. pilot.jsonl is a subset of this construction.
if [[ ! -d "$FROZEN" ]]; then
  "$PY" scripts/freeze_existing_prompts.py --dataset "$DS" --n_pairs "$N" \
    --seed "$SEED" --pilot_size 25 --out_dir "$FROZEN"
fi
PROMPTS="$FROZEN/prompts.jsonl"
if [[ "$PHASE" == pilot ]]; then
  PROMPTS="$FROZEN/pilot.jsonl"
fi

"$PY" scripts/capture_generation_states.py --prompts "$PROMPTS" \
  --model_name "$MODEL" --device "$DEVICE" --torch_dtype bfloat16 \
  --capture_mode readout --max_input_tokens 4096 --max_new_tokens 32 --out_dir "$RUN"

"$PY" scripts/combine_prompt_readouts.py --run_dir "$RUN" --out_dir "$RUN/readouts"

"$PY" scripts/audit_cleaning.py --answers "$RUN/responses.jsonl" \
  --prompts "$PROMPTS" --states "$RUN/readouts/s_minus.npz" \
  --collapse_rule both --tokenizer "$MODEL" --out_dir "$RUN/cleaning"

# References use the unfiltered collection, not the selected flip/collapse cohort.
"$PY" scripts/compute_empirical_means.py --states "$RUN/readouts/s_minus.npz" \
  --answers "$RUN/responses.jsonl" --state s_minus --definition both \
  --tokenizer "$MODEL" --min_per_class 5 --out_dir "$RUN/means_sminus"

echo "Complete. Inspect $RUN/cleaning/summary.json and $RUN/means_sminus/metadata.json"
