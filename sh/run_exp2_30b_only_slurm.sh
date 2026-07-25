#!/bin/bash
#SBATCH --partition=nairr-gpu
#SBATCH --account=drt107
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=96G
#SBATCH --gpus=4
#SBATCH --time=03:00:00

# nairr-gpu allows up to 8 GPUs. If you raise --gpus, also set GPUS30B,
# for example: GPUS30B="0 1 2 3" sbatch sh/run_exp2_30b_only_slurm.sh
set -euo pipefail

# 30B-ish runner for rebuttal experiment 2:
# tri-support -> EKC matrix -> trajectory analysis -> tuned lens -> V/D dose.
#
# Default batch:
#   google/gemma-4-31B-it and Qwen/Qwen3.5-27B over
#   hotpot, 2wikiqa, musique, counterfact, conflictqa on GPUs 1-4.
#
# Example:
#   bash sh/run_exp2_30b_only.sh
#
# Single cell:
#   MODEL30B_NAME="Qwen/Qwen3.5-27B" MODEL30B_SHORT=qwen35_27b \
#   DATASET30B=counterfact GPU30B=1 bash sh/run_exp2_30b_only.sh
#
# To preserve an existing run, set MODEL30B_SHORT to a new tag, e.g.
#   MODEL30B_SHORT=qwen35_27b_fix MODEL30B_NAME="Qwen/Qwen3.5-27B" \
#   DATASET30B=counterfact bash sh/run_exp2_30b_only.sh

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python}"

if [[ -n "${SLURM_JOB_ID:-}" && -z "${GPU30B:-}" && -z "${GPUS30B:-}" && -z "${GPUS:-}" ]]; then
  GPU30B=0
  GPUS30B=0
fi

GPU30B_WAS_SET="${GPU30B+x}"
MODEL30B_NAME="${MODEL30B_NAME:-}"
MODEL30B_SHORT="${MODEL30B_SHORT:-model30b}"
DATASET30B="${DATASET30B:-counterfact}"
GPU30B="${GPU30B:-1}"
MODELS30B="${MODELS30B:-gemma4_31b qwen35_27b}"
DATASETS30B="${DATASETS30B:-hotpot 2wikiqa musique counterfact conflictqa}"
GEMMA4_31B_NAME="${GEMMA4_31B_NAME:-google/gemma-4-31B-it}"
GEMMA4_31B_SHORT="${GEMMA4_31B_SHORT:-gemma4_31b}"
QWEN35_27B_NAME="${QWEN35_27B_NAME:-Qwen/Qwen3.5-27B}"
QWEN35_27B_SHORT="${QWEN35_27B_SHORT:-qwen35_27b}"
SEED="${SEED:-42}"
TORCH_DTYPE="${TORCH_DTYPE:-bfloat16}"

N30B_TRI="${N30B_TRI:-1500}"
N30B_EKC="${N30B_EKC:-800}"
N30B_TUNED="${N30B_TUNED:-600}"
N30B_BRIDGE="${N30B_BRIDGE:-120}"
N30B_MIN_RECOLLAPSE="${N30B_MIN_RECOLLAPSE:-50}"
ALLOW_SMALL_30B="${ALLOW_SMALL_30B:-0}"

MAX_NEW_TOKENS_TRI="${MAX_NEW_TOKENS_TRI:-48}"
MAX_NEW_TOKENS_INT="${MAX_NEW_TOKENS_INT:-12}"

DATASET_PATH="${DATASET_PATH:-}"
DATASET_CONFIG="${DATASET_CONFIG:-distractor}"

TRI_ROOT="${TRI_ROOT:-${ROOT}/outputs/tri_support_matrix}"
EKC_ROOT="${EKC_ROOT:-${ROOT}/outputs/ekc_matrix}"
TRAJ_ROOT="${TRAJ_ROOT:-${ROOT}/outputs/ekc_trajectory}"
TUNED_ROOT="${TUNED_ROOT:-${ROOT}/outputs/ekc_tuned_lens}"
BRIDGE_ROOT="${BRIDGE_ROOT:-${ROOT}/outputs/ekc_bridging_dose}"
LOG_ROOT="${LOG_ROOT:-${ROOT}/outputs/rebuttal_supplements/logs}"

mkdir -p "${LOG_ROOT}"

normalize_dataset() {
  case "$1" in
    2wiki|2wikiqa|2wikimultihopqa|2wikimultihop) echo "2wikimultihop" ;;
    conflictqa|knowledgeconflict|knowledge-conflict|kc|knowledge_conflict) echo "knowledge_conflict" ;;
    hotpotqa|hotpot) echo "hotpot" ;;
    musique|MuSiQue) echo "musique" ;;
    counter_fact|counterfact) echo "counterfact" ;;
    *) echo "$1" ;;
  esac
}

model_spec() {
  case "$1" in
    gemma|gemma4|gemma4_31b|gemma4_31b_it|gemma-4-31b|gemma-4-31B-it|google/gemma-4-31B-it)
      printf '%s\t%s\n' "${GEMMA4_31B_SHORT}" "${GEMMA4_31B_NAME}"
      ;;
    qwen|qwen35|qwen35_27b|qwen3.5_27b|qwen3.5-27b|Qwen3.5-27B|Qwen/Qwen3.5-27B)
      printf '%s\t%s\n' "${QWEN35_27B_SHORT}" "${QWEN35_27B_NAME}"
      ;;
    model30b|custom30b|30b|custom)
      if [[ -z "${MODEL30B_NAME}" ]]; then
        echo "ERROR: MODEL30B_NAME is required for '${1}'." >&2
        return 1
      fi
      printf '%s\t%s\n' "${MODEL30B_SHORT}" "${MODEL30B_NAME}"
      ;;
    *)
      echo "ERROR: unknown MODELS30B entry '${1}'." >&2
      echo "Supported aliases: gemma4_31b qwen35_27b custom30b" >&2
      return 1
      ;;
  esac
}

run_batch() {
  local gpus_raw
  if [[ -n "${GPUS30B:-}" ]]; then
    gpus_raw="${GPUS30B}"
  elif [[ -n "${GPUS:-}" ]]; then
    gpus_raw="${GPUS}"
  elif [[ -n "${GPU30B_WAS_SET}" ]]; then
    gpus_raw="${GPU30B}"
  else
    gpus_raw="1 2 3 4"
  fi

  read -r -a GPUS_IN <<< "${gpus_raw}"
  read -r -a MODELS_IN <<< "${MODELS30B}"
  read -r -a DATASETS_IN <<< "${DATASETS30B}"

  if [[ "${#GPUS_IN[@]}" -lt 1 ]]; then
    echo "ERROR: no GPUs supplied via GPUS30B/GPUS/GPU30B." >&2
    return 2
  fi

  echo "=================================================================="
  echo "  Experiment 2 / 30B batch"
  echo "  models   : ${MODELS30B}"
  echo "  datasets : ${DATASETS30B}"
  echo "  GPUs     : ${GPUS_IN[*]}"
  echo "  N tri/EKC: ${N30B_TRI}/${N30B_EKC}"
  echo "=================================================================="

  local gpu_fifo
  gpu_fifo="$(mktemp -u "${LOG_ROOT}/gpu_fifo.XXXXXX")"
  mkfifo "${gpu_fifo}"
  exec 9<>"${gpu_fifo}"
  rm -f "${gpu_fifo}"
  for gpu in "${GPUS_IN[@]}"; do
    printf '%s\n' "${gpu}" >&9
  done

  local pids=()
  local labels=()
  local spec short full dataset raw_model raw_dataset gpu runner_log
  for raw_model in "${MODELS_IN[@]}"; do
    spec="$(model_spec "${raw_model}")"
    short="${spec%%$'\t'*}"
    full="${spec#*$'\t'}"
    for raw_dataset in "${DATASETS_IN[@]}"; do
      dataset="$(normalize_dataset "${raw_dataset}")"
      read -r gpu <&9
      runner_log="${LOG_ROOT}/exp2_30b_${short}_${dataset}_runner.log"
      (
        set +e
        echo "[start][${short}_${dataset}] GPU ${gpu} -> ${runner_log}"
        MODEL30B_NAME="${full}" \
        MODEL30B_SHORT="${short}" \
        DATASET30B="${dataset}" \
        GPU30B="${gpu}" \
        PYTHON="${PYTHON}" \
        SEED="${SEED}" \
        TORCH_DTYPE="${TORCH_DTYPE}" \
        N30B_TRI="${N30B_TRI}" \
        N30B_EKC="${N30B_EKC}" \
        N30B_TUNED="${N30B_TUNED}" \
        N30B_BRIDGE="${N30B_BRIDGE}" \
        N30B_MIN_RECOLLAPSE="${N30B_MIN_RECOLLAPSE}" \
        ALLOW_SMALL_30B="${ALLOW_SMALL_30B}" \
        MAX_NEW_TOKENS_TRI="${MAX_NEW_TOKENS_TRI}" \
        MAX_NEW_TOKENS_INT="${MAX_NEW_TOKENS_INT}" \
        DATASET_PATH="${DATASET_PATH}" \
        DATASET_CONFIG="${DATASET_CONFIG}" \
        TRI_ROOT="${TRI_ROOT}" \
        EKC_ROOT="${EKC_ROOT}" \
        TRAJ_ROOT="${TRAJ_ROOT}" \
        TUNED_ROOT="${TUNED_ROOT}" \
        BRIDGE_ROOT="${BRIDGE_ROOT}" \
        LOG_ROOT="${LOG_ROOT}" \
          bash "$0" > "${runner_log}" 2>&1
        status=$?
        if [[ "${status}" -eq 0 ]]; then
          echo "[done][${short}_${dataset}]"
        else
          echo "[fail][${short}_${dataset}] exit=${status}; see ${runner_log}" >&2
        fi
        printf '%s\n' "${gpu}" >&9
        exit "${status}"
      ) &
      pids+=("$!")
      labels+=("${short}_${dataset}")
    done
  done

  local failures=0 idx pid label
  for idx in "${!pids[@]}"; do
    pid="${pids[$idx]}"
    label="${labels[$idx]}"
    if wait "${pid}"; then
      echo "  [${label} pid ${pid}] OK"
    else
      echo "  [${label} pid ${pid}] FAIL" >&2
      failures=$((failures + 1))
    fi
  done
  exec 9>&-

  if [[ "${failures}" -ne 0 ]]; then
    echo "[EXP2/30B batch] ${failures} cell(s) failed." >&2
    return 1
  fi
  echo "[EXP2/30B batch] Done."
}

if [[ -z "${MODEL30B_NAME}" ]]; then
  run_batch
  exit $?
fi

DATASET30B="$(normalize_dataset "${DATASET30B}")"
cell="${MODEL30B_SHORT}_${DATASET30B}"
tri_jsonl="${TRI_ROOT}/${cell}/tri_support_per_pair.jsonl"
ekc_npz="${EKC_ROOT}/${cell}/ekc_per_pair.npz"
traj_summary="${TRAJ_ROOT}/${cell}/ekc_trajectory_summary.json"
log_prefix="${LOG_ROOT}/exp2_30b_${cell}"

echo "=================================================================="
echo "  Experiment 2 / 30B-only"
echo "  model       : ${MODEL30B_NAME}"
echo "  short tag   : ${MODEL30B_SHORT}"
echo "  dataset     : ${DATASET30B}"
echo "  GPU         : ${GPU30B}"
echo "  N tri/EKC   : ${N30B_TRI}/${N30B_EKC}"
echo "  outputs     : ${cell}"
echo "=================================================================="

recollapse_count() {
  local summary="$1"
  "${PYTHON}" - "$summary" <<'PY'
import json
import sys

try:
    with open(sys.argv[1], encoding="utf-8") as f:
        d = json.load(f)
    print(int(d["by_scheme"]["mean"]["groups"]["C_recollapse"]))
except Exception:
    print(0)
PY
}

tri_support_sanity() {
  local jsonl="$1"
  "${PYTHON}" - "$jsonl" <<'PY'
import json
import sys
from collections import Counter

path = sys.argv[1]
n = n_q = n_thinking = 0
examples = []
with open(path, encoding="utf-8") as f:
    for line in f:
        if not line.strip():
            continue
        r = json.loads(line)
        n += 1
        n_q += int(r.get("plus_correct", 0))
        p = str(r.get("p_response", "")).strip()
        if p.lower().strip("*#:- ") == "thinking process":
            n_thinking += 1
        if len(examples) < 5:
            examples.append(p)

print(json.dumps({
    "n": n,
    "n_plus_correct": n_q,
    "n_thinking_process_only": n_thinking,
    "examples": examples,
}, ensure_ascii=True))

if n == 0 or n_q == 0 or n_thinking == n:
    sys.exit(1)
PY
}

cd "${ROOT}/src"

echo "[EXP2/30B] tri-support N=${N30B_TRI}"
CUDA_VISIBLE_DEVICES="${GPU30B}" "${PYTHON}" tri_support_scc.py \
  --model_name "${MODEL30B_NAME}" \
  --model_short "${MODEL30B_SHORT}" \
  --dataset "${DATASET30B}" \
  --dataset_path "${DATASET_PATH}" \
  --dataset_config "${DATASET_CONFIG}" \
  --device cuda \
  --torch_dtype "${TORCH_DTYPE}" \
  --n_pairs "${N30B_TRI}" \
  --max_new_tokens "${MAX_NEW_TOKENS_TRI}" \
  --seed "${SEED}" \
  --out_dir "${TRI_ROOT}" \
  > "${log_prefix}_tri.log" 2>&1

echo "[EXP2/30B] tri-support sanity"
if ! tri_support_sanity "${tri_jsonl}"; then
  echo "[EXP2/30B] tri-support sanity failed. Check ${log_prefix}_tri.log" >&2
  echo "[EXP2/30B] The cache likely contains reasoning headers instead of short answers." >&2
  exit 4
fi

echo "[EXP2/30B] EKC matrix N=${N30B_EKC}"
CUDA_VISIBLE_DEVICES="${GPU30B}" "${PYTHON}" evidence_knowledge_competition.py \
  --model_name "${MODEL30B_NAME}" \
  --model_short "${MODEL30B_SHORT}" \
  --dataset "${DATASET30B}" \
  --dataset_path "${DATASET_PATH}" \
  --dataset_config "${DATASET_CONFIG}" \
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

n_crec="$(recollapse_count "${traj_summary}")"
echo "[EXP2/30B] C_recollapse=${n_crec} (minimum requested: ${N30B_MIN_RECOLLAPSE})"
if (( n_crec < N30B_MIN_RECOLLAPSE )) && [[ "${ALLOW_SMALL_30B}" != "1" ]]; then
  echo "[EXP2/30B] Too few recollapse cases. Increase N30B_TRI/N30B_EKC or set ALLOW_SMALL_30B=1." >&2
  exit 3
fi

echo "[EXP2/30B] tuned lens"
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
