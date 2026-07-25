#!/usr/bin/env bash
# run_pipeline.sh — Full EKC pipeline (Steps 0-4)
#
# Runs all stages sequentially for all 9 cells (3 models × 3 datasets).
# Each stage launches 3 models in parallel across 3 GPUs.
#
# Usage:
#   bash sh/run_pipeline.sh 0 1 2       # GPU IDs for qwen/llama/mistral
#   bash sh/run_pipeline.sh 0 1 2 --from 2   # resume from step 2

set -euo pipefail

GPU0="${1:-0}"; GPU1="${2:-1}"; GPU2="${3:-2}"
if [[ "${4:-}" == "--from" ]]; then
  FROM_STEP="${5:-0}"
else
  FROM_STEP="${4:-0}"
fi

PYTHON="${PYTHON:-python}"
MODELS="${MODELS:-qwen llama mistral}"
DATASETS="${DATASETS:-hotpot 2wikimultihop musique}"
EKC_ROOT="${EKC_ROOT:-outputs/ekc_matrix}"
TRAJ_ROOT="${TRAJ_ROOT:-outputs/ekc_trajectory}"

export PYTHON MODELS DATASETS EKC_ROOT TRAJ_ROOT

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

echo "════════════════════════════════════════════════════════════════════"
echo "  EKC Pipeline — GPUs: ${GPU0}/${GPU1}/${GPU2}"
echo "  Models: ${MODELS}"
echo "  Datasets: ${DATASETS}"
echo "  Starting from step: ${FROM_STEP}"
echo "════════════════════════════════════════════════════════════════════"

# Step 0: Tri-Support + Layer baseline + EKC Matrix + Trajectories
if [[ "${FROM_STEP}" -le 0 ]]; then
  echo ""
  echo "━━━━ Step 0: Tri-Support + Layer Baseline + EKC Matrix ━━━━━━━━━━━"
  bash "${SCRIPT_DIR}/run_tri_support_parallel.sh" "${GPU0}" "${GPU1}" "${GPU2}"
  bash "${SCRIPT_DIR}/run_layer_tri_support_parallel.sh" "${GPU0}" "${GPU1}" "${GPU2}"
  bash "${SCRIPT_DIR}/run_ekc.sh" "${GPU0}" "${GPU1}" "${GPU2}"
  (
    cd "${SCRIPT_DIR}/../src"
    "${PYTHON}" ekc_trajectory_analysis.py \
      --in_root  "${SCRIPT_DIR}/../${EKC_ROOT}" \
      --out_root "${SCRIPT_DIR}/../${TRAJ_ROOT}" \
      --schemes  "${SCHEME:-mean}" \
      --n_boot   "${N_BOOTSTRAP:-500}" \
      --seed     "${SEED:-42}"
  )
fi

# Step 1: Tuned Lens
if [[ "${FROM_STEP}" -le 1 ]]; then
  echo ""
  echo "━━━━ Step 1: Logit Lens + Linear Margin Lens ━━━━━━━━━━━━━━━━━━━━"
  bash "${SCRIPT_DIR}/run_tuned_lens.sh" "${GPU0}" "${GPU1}" "${GPU2}"
fi

# Step 2: Causal Intervention
if [[ "${FROM_STEP}" -le 2 ]]; then
  echo ""
  echo "━━━━ Step 2: Causal Intervention ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
  bash "${SCRIPT_DIR}/run_intervention.sh" "${GPU0}" "${GPU1}" "${GPU2}"
fi

# Step 3: Bridging + Dose-Response
if [[ "${FROM_STEP}" -le 3 ]]; then
  echo ""
  echo "━━━━ Step 3: Bridging + Dose-Response ━━━━━━━━━━━━━━━━━━━━━━━━━━━"
  bash "${SCRIPT_DIR}/run_bridging_dose.sh" "${GPU0}" "${GPU1}" "${GPU2}"
fi

# Step 4: Evidence Direction
if [[ "${FROM_STEP}" -le 4 ]]; then
  echo ""
  echo "━━━━ Step 4: Evidence Direction ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
  bash "${SCRIPT_DIR}/run_evidence_direction.sh" "${GPU0}" "${GPU1}" "${GPU2}"
fi

echo ""
echo "════════════════════════════════════════════════════════════════════"
echo "  Pipeline complete."
echo "════════════════════════════════════════════════════════════════════"
