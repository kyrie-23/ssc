#!/usr/bin/env bash
# Causal evidence direction and dose-response.
#
# Usage:
#   bash sh/run_evidence_direction.sh 0 1 2

set -euo pipefail

GPU0="${1:-0}"; GPU1="${2:-1}"; GPU2="${3:-2}"

PYTHON="${PYTHON:-python}"
MODELS="${MODELS:-qwen llama mistral}"
DATASETS="${DATASETS:-hotpot 2wikimultihop musique}"
N_PAIRS_MAX="${N_PAIRS_MAX:-200}"
SEED="${SEED:-42}"
LAMBDAS="${LAMBDAS:-0.5,1.0,1.5,2.0,3.0}"
WINDOW_MODE="${WINDOW_MODE:-evidence_peak}"
TORCH_DTYPE="${TORCH_DTYPE:-bfloat16}"

EKC_ROOT="${EKC_ROOT:-outputs/ekc_matrix}"
TRAJ_ROOT="${TRAJ_ROOT:-outputs/ekc_trajectory}"
TRI_ROOT="${TRI_ROOT:-outputs/tri_support_matrix}"
OUT_ROOT="${OUT_ROOT:-outputs/ekc_evidence_direction}"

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
echo "  Evidence Direction"
echo "  MODELS=${MODELS}  DATASETS=${DATASETS}  N=${N_PAIRS_MAX}"
echo "=================================================================="

run_model() {
  local SHORT="$1"
  local FULL="${MODEL_FULL[${SHORT}]:-}"
  local GPU_ID="${MODEL_GPU[${SHORT}]:-0}"
  [[ -z "${FULL}" ]] && { echo "[EVDIR][${SHORT}] SKIP unknown model"; return; }

  for DS in $DATASETS; do
    local CELL="${SHORT}_${DS}"
    local OUT="${ROOT}/${OUT_ROOT}/${CELL}"
    local TL_DIR="${ROOT}/outputs/ekc_tuned_lens/${CELL}"
    local LOG="${LOG_DIR}/EVDIR_${CELL}.log"
    echo "[EVDIR][${CELL}] GPU ${GPU_ID}"

    CUDA_VISIBLE_DEVICES="${GPU_ID}" "$PYTHON" ekc_evidence_direction.py \
      --model_name        "${FULL}" \
      --model_short       "${SHORT}" \
      --dataset           "${DS}" \
      --device            cuda \
      --torch_dtype       "${TORCH_DTYPE}" \
      --ekc_root          "${ROOT}/${EKC_ROOT}" \
      --traj_root         "${ROOT}/${TRAJ_ROOT}" \
      --tri_support_root  "${ROOT}/${TRI_ROOT}" \
      --tuned_lens_dir    "${TL_DIR}" \
      --out_dir           "${OUT}" \
      --window_mode       "${WINDOW_MODE}" \
      --lambdas           "${LAMBDAS}" \
      --n_pairs_max       "${N_PAIRS_MAX}" \
      --seed              "${SEED}" \
      2>&1 | tee "${LOG}"
  done
}

PIDS=()
for SHORT in $MODELS; do
  ALL_LOG="${LOG_DIR}/EVDIR_${SHORT}_all.log"
  ( run_model "${SHORT}" ) > "${ALL_LOG}" 2>&1 &
  PIDS+=("$!")
  echo "  Launched ${SHORT} PID $! log=${ALL_LOG}"
done

FAIL=0
for PID in "${PIDS[@]}"; do
  if wait "${PID}"; then echo "  [${PID}] OK"; else echo "  [${PID}] FAIL"; FAIL=1; fi
done

exit "${FAIL}"
