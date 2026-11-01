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
MEANS_DEFINITION="${MEANS_DEFINITION:-both}"
REQUIRE_COUNT="${REQUIRE_COUNT:-0}"
DATASET_CONFIG="${DATASET_CONFIG:-distractor}"
FROZEN="${FROZEN:-nc_out/frozen_${DS}_${N}_seed${SEED}}"
RUN="${RUN:-nc_out/${DS}_${N}_${PHASE}_readout}"

# Freeze the complete sample first. pilot.jsonl is a subset of this construction.
if [[ ! -d "$FROZEN" ]]; then
  FREEZE_ARGS=(--dataset_config "$DATASET_CONFIG")
  if [[ "$REQUIRE_COUNT" == 1 ]]; then FREEZE_ARGS+=(--require_count); fi
  if [[ -n "${DATASET_PATH:-}" ]]; then FREEZE_ARGS+=(--dataset_path "$DATASET_PATH"); fi
  "$PY" scripts/freeze_existing_prompts.py --dataset "$DS" --n_pairs "$N" \
    --seed "$SEED" --pilot_size 25 --out_dir "$FROZEN" "${FREEZE_ARGS[@]}"
fi
if [[ "$REQUIRE_COUNT" == 1 ]]; then
  "$PY" -c 'import json,sys; from pathlib import Path; m=json.loads((Path(sys.argv[1])/"metadata.json").read_text()); assert m["dataset"]==sys.argv[3] and m["seed"]==int(sys.argv[4]) and m["constructed_saved"]==int(sys.argv[2]), "Frozen dataset/count/seed differs from request"' "$FROZEN" "$N" "$DS" "$SEED"
fi
PROMPTS="$FROZEN/prompts.jsonl"
if [[ "$PHASE" == pilot ]]; then
  PROMPTS="$FROZEN/pilot.jsonl"
fi

CAPTURE_ARGS=()
TOKENIZER_ARGS=()
if [[ "${RESUME:-0}" == 1 ]]; then CAPTURE_ARGS+=(--resume); fi
if [[ -n "${MODEL_REVISION:-}" ]]; then
  CAPTURE_ARGS+=(--revision "$MODEL_REVISION")
  TOKENIZER_ARGS+=(--tokenizer_revision "$MODEL_REVISION")
fi
"$PY" scripts/capture_generation_states.py --prompts "$PROMPTS" \
  --model_name "$MODEL" --device "$DEVICE" --torch_dtype bfloat16 \
  --capture_mode readout --max_input_tokens "${MAX_INPUT_TOKENS:-4096}" --max_new_tokens 32 --out_dir "$RUN" "${CAPTURE_ARGS[@]}"

"$PY" scripts/combine_prompt_readouts.py --run_dir "$RUN" --out_dir "$RUN/readouts"

"$PY" scripts/audit_cleaning.py --answers "$RUN/responses.jsonl" \
  --prompts "$PROMPTS" --states "$RUN/readouts/s_minus.npz" \
  --collapse_rule both --tokenizer "$MODEL" --out_dir "$RUN/cleaning" "${TOKENIZER_ARGS[@]}"

# References use the unfiltered collection, not the selected flip/collapse cohort.
"$PY" scripts/compute_empirical_means.py --states "$RUN/readouts/s_minus.npz" \
  --answers "$RUN/responses.jsonl" --state s_minus --definition "$MEANS_DEFINITION" \
  --tokenizer "$MODEL" --min_per_class 2 --out_dir "$RUN/means_sminus" "${TOKENIZER_ARGS[@]}"

echo "Complete. Inspect $RUN/cleaning/summary.json and $RUN/means_sminus/metadata.json"
