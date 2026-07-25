#!/usr/bin/env bash
# Tri-support SSC cache builder.
#
# Usage:
#   bash sh/run_tri_support_parallel.sh 0 1 2
#   MODELS="qwen" DATASETS="counterfact knowledge_conflict" bash sh/run_tri_support_parallel.sh 0
#
# Env:
#   PYTHON=python
#   MODELS="qwen llama mistral"
#   DATASETS="hotpot 2wikimultihop musique counterfact knowledge_conflict"
#   N_PAIRS=500
#   MAX_NEW_TOKENS=48
#   SEED=42
#   OUT_ROOT=outputs/tri_support_matrix

set -euo pipefail

GPU0="${1:-0}"; GPU1="${2:-1}"; GPU2="${3:-2}"

PYTHON="${PYTHON:-python}"
MODELS="${MODELS:-qwen llama mistral}"
DATASETS="${DATASETS:-hotpot 2wikimultihop musique}"
N_PAIRS="${N_PAIRS:-500}"
MAX_NEW="${MAX_NEW_TOKENS:-48}"
SEED="${SEED:-42}"
OUT_ROOT="${OUT_ROOT:-outputs/tri_support_matrix}"
TORCH_DTYPE="${TORCH_DTYPE:-bfloat16}"

MAX_LEN_HOTPOT="${MAX_LEN_HOTPOT:-4096}"
MAX_LEN_2WIKI="${MAX_LEN_2WIKI:-4096}"
MAX_LEN_MUSIQUE="${MAX_LEN_MUSIQUE:-6144}"
MAX_LEN_COUNTERFACT="${MAX_LEN_COUNTERFACT:-2048}"
MAX_LEN_KNOWLEDGE_CONFLICT="${MAX_LEN_KNOWLEDGE_CONFLICT:-2048}"

declare -A MODEL_FULL=(
  [qwen]="Qwen/Qwen2.5-7B-Instruct"
  [llama]="meta-llama/Llama-3.1-8B-Instruct"
  [mistral]="mistralai/Mistral-7B-Instruct-v0.3"
)
declare -A MODEL_GPU=(
  [qwen]="${GPU0}"
  [llama]="${GPU1}"
  [mistral]="${GPU2}"
)

pick_max_len() {
  case "$1" in
    hotpot) echo "${MAX_LEN_HOTPOT}" ;;
    2wikimultihop) echo "${MAX_LEN_2WIKI}" ;;
    musique) echo "${MAX_LEN_MUSIQUE}" ;;
    counterfact) echo "${MAX_LEN_COUNTERFACT}" ;;
    knowledge_conflict) echo "${MAX_LEN_KNOWLEDGE_CONFLICT}" ;;
    *) echo 4096 ;;
  esac
}

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT/src"

LOG_DIR="${ROOT}/${OUT_ROOT}/logs"
mkdir -p "${LOG_DIR}"

echo "=================================================================="
echo "  Tri-support SSC"
echo "  MODELS=${MODELS}  DATASETS=${DATASETS}  N=${N_PAIRS}"
echo "=================================================================="

run_model() {
  local SHORT="$1"
  local FULL="${MODEL_FULL[${SHORT}]:-}"
  local GPU_ID="${MODEL_GPU[${SHORT}]:-0}"
  [[ -z "${FULL}" ]] && { echo "[TRI][${SHORT}] SKIP unknown model"; return; }

  for DS in $DATASETS; do
    local CELL="${SHORT}_${DS}"
    local LOG="${LOG_DIR}/TRI_${CELL}.log"
    local MAXLEN
    MAXLEN="$(pick_max_len "${DS}")"
    echo "[TRI][${CELL}] GPU ${GPU_ID} max_length=${MAXLEN}"

    CUDA_VISIBLE_DEVICES="${GPU_ID}" "$PYTHON" tri_support_scc.py \
      --model_name     "${FULL}" \
      --model_short    "${SHORT}" \
      --dataset        "${DS}" \
      --device         cuda \
      --torch_dtype    "${TORCH_DTYPE}" \
      --n_pairs        "${N_PAIRS}" \
      --max_new_tokens "${MAX_NEW}" \
      --max_length     "${MAXLEN}" \
      --seed           "${SEED}" \
      --out_dir        "${ROOT}/${OUT_ROOT}" \
      2>&1 | tee "${LOG}"
  done
}

PIDS=()
for SHORT in $MODELS; do
  ALL_LOG="${LOG_DIR}/TRI_${SHORT}_all.log"
  ( run_model "${SHORT}" ) > "${ALL_LOG}" 2>&1 &
  PIDS+=("$!")
  echo "  Launched ${SHORT} PID $! log=${ALL_LOG}"
done

FAIL=0
for PID in "${PIDS[@]}"; do
  if wait "${PID}"; then echo "  [${PID}] OK"; else echo "  [${PID}] FAIL"; FAIL=1; fi
done

exit "${FAIL}"
