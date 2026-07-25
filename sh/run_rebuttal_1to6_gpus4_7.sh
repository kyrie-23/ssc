#!/usr/bin/env bash
set -euo pipefail

# Orchestrate rebuttal.md experiments 1-6 on GPUs 4-7.
#
# Design:
#   - Experiments 1,3,4,5,6 use the existing 7B cells only.
#   - Experiment 2 is the 30B replication package and is the only place where
#     MODEL30B_NAME is used.
#
# Default dataset is CounterFact because it produced the most recollapse cases
# in the current outputs. Override DATASETS / DATASET30B if needed.
#
# Required for experiment 2:
#   MODEL30B_NAME="hf/org-or-local-30b-model"
#
# Examples:
#   MODEL30B_NAME="Qwen/Qwen3-32B" bash sh/run_rebuttal_1to6_gpus4_7.sh
#
#   BASE_MODELS="qwen" EXPERIMENTS_7B="balanced_probe,layer_topk" \
#   RUN_EXP2_30B=0 bash sh/run_rebuttal_1to6_gpus4_7.sh
#
#   MODEL30B_NAME="/path/to/30b" GPU30B=6 DATASET30B=counterfact \
#   RUN_7B_30B_PARALLEL=0 N30B_TRI=1500 N30B_EKC=800 \
#   bash sh/run_rebuttal_1to6_gpus4_7.sh

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python}"

GPU_7B_0="${GPU_7B_0:-4}"
GPU_7B_1="${GPU_7B_1:-5}"
GPU_7B_2="${GPU_7B_2:-6}"
GPU30B="${GPU30B:-7}"

BASE_MODELS="${BASE_MODELS:-qwen llama mistral}"
DATASETS="${DATASETS:-counterfact}"
SEED="${SEED:-42}"
TORCH_DTYPE="${TORCH_DTYPE:-bfloat16}"

RUN_EXP1_3_6_7B="${RUN_EXP1_3_6_7B:-1}"
RUN_EXP2_30B="${RUN_EXP2_30B:-1}"
RUN_7B_30B_PARALLEL="${RUN_7B_30B_PARALLEL:-1}"

# rebuttal_supplement_experiments.py names.
# This covers rebuttal.md #1 and #3-#6. #2 is handled separately below.
EXPERIMENTS_7B="${EXPERIMENTS_7B:-balanced_probe,evidence_direction,nc_geometry,layer_topk,additive_patching,rescue_ceiling}"

N_RESAMPLING_SEEDS="${N_RESAMPLING_SEEDS:-8}"
N_PROBE_PER_GROUP="${N_PROBE_PER_GROUP:-160}"
N_BALANCED_PER_GROUP="${N_BALANCED_PER_GROUP:-80}"
N_NC_PAIRS="${N_NC_PAIRS:-200}"
N_NC_INTERVENTION_PAIRS="${N_NC_INTERVENTION_PAIRS:-20}"
N_INTERVENTION_PAIRS="${N_INTERVENTION_PAIRS:-25}"
WINDOW_MODE="${WINDOW_MODE:-evidence_peak}"

# 30B replication settings: tri -> EKC -> trajectory -> tuned lens -> V/D dose.
MODEL30B_NAME="${MODEL30B_NAME:-}"
MODEL30B_SHORT="${MODEL30B_SHORT:-model30b}"
DATASET30B="${DATASET30B:-counterfact}"
N30B_TRI="${N30B_TRI:-1000}"
N30B_EKC="${N30B_EKC:-600}"
N30B_TUNED="${N30B_TUNED:-600}"
N30B_BRIDGE="${N30B_BRIDGE:-120}"
N30B_MIN_RECOLLAPSE="${N30B_MIN_RECOLLAPSE:-50}"
ALLOW_SMALL_30B="${ALLOW_SMALL_30B:-0}"
MAX_NEW_TOKENS_TRI="${MAX_NEW_TOKENS_TRI:-48}"
MAX_NEW_TOKENS_INT="${MAX_NEW_TOKENS_INT:-12}"

TRI_ROOT="${TRI_ROOT:-${ROOT}/outputs/tri_support_matrix}"
EKC_ROOT="${EKC_ROOT:-${ROOT}/outputs/ekc_matrix}"
TRAJ_ROOT="${TRAJ_ROOT:-${ROOT}/outputs/ekc_trajectory}"
TUNED_ROOT="${TUNED_ROOT:-${ROOT}/outputs/ekc_tuned_lens}"
BRIDGE_ROOT="${BRIDGE_ROOT:-${ROOT}/outputs/ekc_bridging_dose}"
REB_ROOT="${REB_ROOT:-${ROOT}/outputs/rebuttal_supplements}"
LOG_ROOT="${LOG_ROOT:-${ROOT}/outputs/rebuttal_supplements/logs}"
mkdir -p "${LOG_ROOT}"

echo "=================================================================="
echo "  Rebuttal experiments 1-6"
echo "  7B experiments 1,3,4,5,6 : ${EXPERIMENTS_7B}"
echo "  7B models/datasets       : ${BASE_MODELS} / ${DATASETS}"
echo "  7B GPUs                  : ${GPU_7B_0},${GPU_7B_1},${GPU_7B_2}"
echo "  30B experiment 2         : ${MODEL30B_NAME:-<disabled unless set>}"
echo "  30B GPU                  : ${GPU30B}"
echo "  7B/30B parallel          : ${RUN_7B_30B_PARALLEL}"
echo "=================================================================="

run_7b_model() {
  local short="$1"
  local gpu="$2"
  for ds in ${DATASETS}; do
    local log="${LOG_ROOT}/rebuttal_${short}_${ds}.log"
    echo "[7B][${short}_${ds}] GPU ${gpu} -> ${log}"
    EXPERIMENTS="${EXPERIMENTS_7B}" \
    N_RESAMPLING_SEEDS="${N_RESAMPLING_SEEDS}" \
    N_PROBE_PER_GROUP="${N_PROBE_PER_GROUP}" \
    N_BALANCED_PER_GROUP="${N_BALANCED_PER_GROUP}" \
    N_NC_PAIRS="${N_NC_PAIRS}" \
    N_NC_INTERVENTION_PAIRS="${N_NC_INTERVENTION_PAIRS}" \
    N_INTERVENTION_PAIRS="${N_INTERVENTION_PAIRS}" \
    TORCH_DTYPE="${TORCH_DTYPE}" \
    WINDOW_MODE="${WINDOW_MODE}" \
    OUT_DIR="${REB_ROOT}/${short}_${ds}" \
      bash "${ROOT}/sh/run_rebuttal_supplements.sh" "${gpu}" "${short}" "${ds}" \
      > "${log}" 2>&1
  done
}

run_7b_suite() {
  if [[ "${RUN_EXP1_3_6_7B}" != "1" ]]; then
    echo "[7B] RUN_EXP1_3_6_7B=${RUN_EXP1_3_6_7B}; skipping 7B experiments."
    return 0
  fi

  echo
  echo "---- Experiments 1,3,4,5,6 on 7B models ----"
  local pids=()
  local i=0
  local short gpu pid fail
  for short in ${BASE_MODELS}; do
    case "$((i % 3))" in
      0) gpu="${GPU_7B_0}" ;;
      1) gpu="${GPU_7B_1}" ;;
      *) gpu="${GPU_7B_2}" ;;
    esac
    ( run_7b_model "${short}" "${gpu}" ) &
    pids+=("$!")
    i=$((i + 1))
  done
  fail=0
  for pid in "${pids[@]}"; do
    if wait "${pid}"; then
      echo "  [7B pid ${pid}] OK"
    else
      echo "  [7B pid ${pid}] FAIL"
      fail=1
    fi
  done
  return "${fail}"
}

recollapse_count() {
  local summary="$1"
  "${PYTHON}" - "$summary" <<'PY'
import json, sys
p = sys.argv[1]
with open(p) as f:
    d = json.load(f)
try:
    print(int(d["by_scheme"]["mean"]["groups"]["C_recollapse"]))
except Exception:
    print(0)
PY
}

run_exp2_30b() {
  if [[ -z "${MODEL30B_NAME}" ]]; then
    echo "[EXP2/30B] MODEL30B_NAME is not set; skipping experiment 2."
    return 0
  fi

  local cell="${MODEL30B_SHORT}_${DATASET30B}"
  local tri_jsonl="${TRI_ROOT}/${cell}/tri_support_per_pair.jsonl"
  local ekc_npz="${EKC_ROOT}/${cell}/ekc_per_pair.npz"
  local traj_summary="${TRAJ_ROOT}/${cell}/ekc_trajectory_summary.json"
  local log_prefix="${LOG_ROOT}/exp2_30b_${cell}"

  echo
  echo "---- Experiment 2: 30B replication package (${cell}) ----"
  echo "     MODEL30B_NAME=${MODEL30B_NAME}"
  echo "     GPU30B=${GPU30B}"

  cd "${ROOT}/src"

  echo "[EXP2/30B] tri-support N=${N30B_TRI}"
  CUDA_VISIBLE_DEVICES="${GPU30B}" "${PYTHON}" tri_support_scc.py \
    --model_name "${MODEL30B_NAME}" \
    --model_short "${MODEL30B_SHORT}" \
    --dataset "${DATASET30B}" \
    --device cuda \
    --torch_dtype "${TORCH_DTYPE}" \
    --n_pairs "${N30B_TRI}" \
    --max_new_tokens "${MAX_NEW_TOKENS_TRI}" \
    --seed "${SEED}" \
    --out_dir "${TRI_ROOT}" \
    > "${log_prefix}_tri.log" 2>&1

  echo "[EXP2/30B] EKC matrix N=${N30B_EKC}"
  CUDA_VISIBLE_DEVICES="${GPU30B}" "${PYTHON}" evidence_knowledge_competition.py \
    --model_name "${MODEL30B_NAME}" \
    --model_short "${MODEL30B_SHORT}" \
    --dataset "${DATASET30B}" \
    --device cuda \
    --torch_dtype "${TORCH_DTYPE}" \
    --n_pairs "${N30B_EKC}" \
    --load_n_pairs "${N30B_TRI}" \
    --reuse_tri_support_jsonl "${tri_jsonl}" \
    --seed "${SEED}" \
    --out_dir "${EKC_ROOT}" \
    > "${log_prefix}_ekc.log" 2>&1

  echo "[EXP2/30B] trajectory analysis"
  CUDA_VISIBLE_DEVICES="${GPU30B}" "${PYTHON}" ekc_trajectory_analysis.py \
    --npz "${ekc_npz}" \
    --out_dir "${TRAJ_ROOT}/${cell}" \
    --schemes mean \
    --n_boot 500 \
    --seed "${SEED}" \
    > "${log_prefix}_traj.log" 2>&1

  local n_crec
  n_crec="$(recollapse_count "${traj_summary}")"
  echo "[EXP2/30B] C_recollapse=${n_crec} (minimum requested: ${N30B_MIN_RECOLLAPSE})"
  if (( n_crec < N30B_MIN_RECOLLAPSE )) && [[ "${ALLOW_SMALL_30B}" != "1" ]]; then
    echo "[EXP2/30B] Too few recollapse cases. Increase N30B_TRI/N30B_EKC or set ALLOW_SMALL_30B=1." >&2
    exit 3
  fi

  echo "[EXP2/30B] tuned lens: full lens / translation lens / naive lens"
  CUDA_VISIBLE_DEVICES="${GPU30B}" "${PYTHON}" ekc_tuned_lens.py \
    --model_name "${MODEL30B_NAME}" \
    --model_short "${MODEL30B_SHORT}" \
    --dataset "${DATASET30B}" \
    --device cuda \
    --torch_dtype "${TORCH_DTYPE}" \
    --ekc_root "${EKC_ROOT}" \
    --traj_root "${TRAJ_ROOT}" \
    --tri_support_root "${TRI_ROOT}" \
    --out_dir "${TUNED_ROOT}/${cell}" \
    --n_pairs_max "${N30B_TUNED}" \
    --seed "${SEED}" \
    > "${log_prefix}_tuned.log" 2>&1

  echo "[EXP2/30B] V-D cosine + V-only/D-only dose response"
  CUDA_VISIBLE_DEVICES="${GPU30B}" "${PYTHON}" ekc_bridging_dose.py \
    --model_name "${MODEL30B_NAME}" \
    --model_short "${MODEL30B_SHORT}" \
    --dataset "${DATASET30B}" \
    --device cuda \
    --torch_dtype "${TORCH_DTYPE}" \
    --ekc_root "${EKC_ROOT}" \
    --traj_root "${TRAJ_ROOT}" \
    --tri_support_root "${TRI_ROOT}" \
    --tuned_lens_dir "${TUNED_ROOT}/${cell}" \
    --out_dir "${BRIDGE_ROOT}/${cell}" \
    --scheme mean \
    --window_mode evidence_peak \
    --n_pairs_max "${N30B_BRIDGE}" \
    --max_new_tokens "${MAX_NEW_TOKENS_INT}" \
    --seed "${SEED}" \
    > "${log_prefix}_bridge.log" 2>&1

  echo "[EXP2/30B] Done. Key outputs:"
  echo "  ${TRI_ROOT}/${cell}/tri_support_summary.json"
  echo "  ${EKC_ROOT}/${cell}/ekc_summary.json"
  echo "  ${TRAJ_ROOT}/${cell}/ekc_trajectory_summary.json"
  echo "  ${TUNED_ROOT}/${cell}/tuned_lens_summary.json"
  echo "  ${BRIDGE_ROOT}/${cell}/bridging_dose_combined.json"
}

if [[ "${RUN_7B_30B_PARALLEL}" == "1" && "${RUN_EXP1_3_6_7B}" == "1" && "${RUN_EXP2_30B}" == "1" ]]; then
  if [[ "${GPU30B}" == "${GPU_7B_0}" || "${GPU30B}" == "${GPU_7B_1}" || "${GPU30B}" == "${GPU_7B_2}" ]]; then
    echo "[WARN] GPU30B=${GPU30B} overlaps with a 7B GPU. Set RUN_7B_30B_PARALLEL=0 or choose a distinct GPU30B if memory is tight." >&2
  fi

  echo
  echo "---- Launching 7B and 30B branches concurrently ----"
  pids=()
  labels=()
  ( run_7b_suite ) &
  pids+=("$!")
  labels+=("7B")
  ( run_exp2_30b ) &
  pids+=("$!")
  labels+=("EXP2/30B")

  fail=0
  for idx in "${!pids[@]}"; do
    pid="${pids[$idx]}"
    label="${labels[$idx]}"
    if wait "${pid}"; then
      echo "  [${label} pid ${pid}] OK"
    else
      echo "  [${label} pid ${pid}] FAIL"
      fail=1
    fi
  done
  [[ "${fail}" == "0" ]] || exit "${fail}"
else
  run_7b_suite
  if [[ "${RUN_EXP2_30B}" == "1" ]]; then
    run_exp2_30b
  else
    echo "[EXP2/30B] RUN_EXP2_30B=${RUN_EXP2_30B}; skipping experiment 2."
  fi
fi

echo
echo "All requested rebuttal runs finished."
