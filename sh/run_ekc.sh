#!/usr/bin/env bash
# Layerwise Evidence-Knowledge Competition / SSC matrix.
#
# Usage:
#   bash sh/run_ekc.sh 0 1 2

set -euo pipefail

GPU0="${1:-0}"; GPU1="${2:-1}"; GPU2="${3:-2}"

PYTHON="${PYTHON:-python}"
MODELS="${MODELS:-qwen llama mistral}"
DATASETS="${DATASETS:-hotpot 2wikimultihop musique}"
N_PAIRS="${N_PAIRS_EKC:-${N_PAIRS:-200}}"
LOAD_N_PAIRS="${LOAD_N_PAIRS:-0}"
SEED="${SEED:-42}"
TRI_SUPPORT_SEED="${TRI_SUPPORT_SEED:-12345}"
N_BOOTSTRAP="${N_BOOTSTRAP:-500}"
TORCH_DTYPE="${TORCH_DTYPE:-bfloat16}"
REUSE_RESPONSES="${REUSE_RESPONSES:-1}"
SKIP_MISSING="${SKIP_MISSING:-1}"

OUT_ROOT="${OUT_ROOT:-outputs/ekc_matrix}"
TRI_ROOT="${TRI_ROOT:-outputs/tri_support_matrix}"
LAYER_TRI_ROOT="${LAYER_TRI_ROOT:-outputs/layer_tri_support}"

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

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT/src"

LOG_DIR="${ROOT}/${OUT_ROOT}/logs"
mkdir -p "${LOG_DIR}"

echo "=================================================================="
echo "  EKC / SSC matrix"
echo "  MODELS=${MODELS}  DATASETS=${DATASETS}  N=${N_PAIRS}"
echo "=================================================================="

run_model() {
  local SHORT="$1"
  local FULL="${MODEL_FULL[${SHORT}]:-}"
  local GPU_ID="${MODEL_GPU[${SHORT}]:-0}"
  [[ -z "${FULL}" ]] && { echo "[EKC][${SHORT}] SKIP unknown model"; return; }

  for DS in $DATASETS; do
    local CELL="${SHORT}_${DS}"
    local TRI_JSONL="${ROOT}/${TRI_ROOT}/${CELL}/tri_support_per_pair.jsonl"
    local LAYER_JSONL="${ROOT}/${LAYER_TRI_ROOT}/${CELL}/layer_tri_support_per_pair.jsonl"
    local LOG="${LOG_DIR}/EKC_${CELL}.log"
    local TRI_FLAG=()
    local LAYER_FLAG=()
    local LOAD_FLAG=()

    if [[ "${REUSE_RESPONSES}" == "1" && -f "${TRI_JSONL}" ]]; then
      TRI_FLAG=(--reuse_tri_support_jsonl "${TRI_JSONL}")
    elif [[ "${REUSE_RESPONSES}" == "1" && "${SKIP_MISSING}" == "1" ]]; then
      echo "[EKC][${CELL}] SKIP missing ${TRI_JSONL}"
      continue
    fi
    if [[ -f "${LAYER_JSONL}" ]]; then
      LAYER_FLAG=(--layer_tri_support_jsonl "${LAYER_JSONL}")
    fi
    if [[ "${LOAD_N_PAIRS}" != "0" ]]; then
      LOAD_FLAG=(--load_n_pairs "${LOAD_N_PAIRS}")
    fi

    echo "[EKC][${CELL}] GPU ${GPU_ID}"
    CUDA_VISIBLE_DEVICES="${GPU_ID}" "$PYTHON" evidence_knowledge_competition.py \
      --model_name        "${FULL}" \
      --model_short       "${SHORT}" \
      --dataset           "${DS}" \
      --device            cuda \
      --torch_dtype       "${TORCH_DTYPE}" \
      --n_pairs           "${N_PAIRS}" \
      --seed              "${SEED}" \
      --tri_support_seed  "${TRI_SUPPORT_SEED}" \
      --n_bootstrap       "${N_BOOTSTRAP}" \
      --out_dir           "${ROOT}/${OUT_ROOT}" \
      "${LOAD_FLAG[@]}" \
      "${TRI_FLAG[@]}" \
      "${LAYER_FLAG[@]}" \
      2>&1 | tee "${LOG}"
  done
}

PIDS=()
for SHORT in $MODELS; do
  ALL_LOG="${LOG_DIR}/EKC_${SHORT}_all.log"
  ( run_model "${SHORT}" ) > "${ALL_LOG}" 2>&1 &
  PIDS+=("$!")
  echo "  Launched ${SHORT} PID $! log=${ALL_LOG}"
done

FAIL=0
for PID in "${PIDS[@]}"; do
  if wait "${PID}"; then echo "  [${PID}] OK"; else echo "  [${PID}] FAIL"; FAIL=1; fi
done

exit "${FAIL}"
