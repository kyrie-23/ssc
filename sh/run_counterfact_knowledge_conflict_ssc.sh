#!/usr/bin/env bash
# Full SSC reproduction on CounterFact and Knowledge Conflict / ConflictQA.
#
# Usage:
#   bash sh/run_counterfact_knowledge_conflict_ssc.sh 0 1 2
#
# Common overrides:
#   MODELS="qwen" DATASETS="counterfact" bash sh/run_counterfact_knowledge_conflict_ssc.sh 0
#   STAGES="tri layer ekc traj tuned intervention bridge evdir"  # default: all
#   N_PAIRS=500 N_PAIRS_LAYER=200 N_PAIRS_EKC=200
#   SSC_COUNTERFACT_PATH=/path/to/counterfact.json
#   SSC_CONFLICTQA_FILE=conflictQA-popQA-qwen7b.json

set -euo pipefail

GPU0="${1:-0}"; GPU1="${2:-1}"; GPU2="${3:-2}"

PYTHON="${PYTHON:-python}"
MODELS="${MODELS:-qwen llama mistral}"
DATASETS="${DATASETS:-counterfact knowledge_conflict}"
STAGES="${STAGES:-all}"
SEED="${SEED:-42}"

N_PAIRS_TRI="${N_PAIRS_TRI:-${N_PAIRS:-500}}"
N_PAIRS_LAYER="${N_PAIRS_LAYER:-200}"
N_PAIRS_EKC="${N_PAIRS_EKC:-200}"
N_PAIRS_MAX="${N_PAIRS_MAX:-80}"
N_BOOTSTRAP="${N_BOOTSTRAP:-500}"

EKC_ROOT="${EKC_ROOT:-outputs/ekc_matrix}"
TRAJ_ROOT="${TRAJ_ROOT:-outputs/ekc_trajectory}"
TRI_ROOT="${TRI_ROOT:-outputs/tri_support_matrix}"
LAYER_TRI_ROOT="${LAYER_TRI_ROOT:-outputs/layer_tri_support}"

ROOT="$(cd "$(dirname "$0")/.." && pwd)"

has_stage() {
  [[ " ${STAGES} " == *" all "* || " ${STAGES} " == *" $1 "* ]]
}

export PYTHON MODELS DATASETS SEED N_BOOTSTRAP
export EKC_ROOT TRAJ_ROOT TRI_ROOT LAYER_TRI_ROOT

echo "=================================================================="
echo "  Full SSC reproduction"
echo "  datasets : ${DATASETS}"
echo "  models   : ${MODELS}"
echo "  GPUs     : ${GPU0}/${GPU1}/${GPU2}"
echo "  stages   : ${STAGES}"
echo "  N tri/layer/ekc/int : ${N_PAIRS_TRI}/${N_PAIRS_LAYER}/${N_PAIRS_EKC}/${N_PAIRS_MAX}"
echo "=================================================================="
echo "  CounterFact path: ${SSC_COUNTERFACT_PATH:-${COUNTERFACT_PATH:-auto}}"
echo "  ConflictQA file : ${SSC_CONFLICTQA_FILE:-${CONFLICTQA_FILE:-conflictQA-popQA-qwen7b.json}}"
echo "=================================================================="

if has_stage tri; then
  echo
  echo "---- Stage tri: s+/s-/s0 generation cache ----"
  N_PAIRS="${N_PAIRS_TRI}" OUT_ROOT="${TRI_ROOT}" \
    bash "${ROOT}/sh/run_tri_support_parallel.sh" "${GPU0}" "${GPU1}" "${GPU2}"
fi

if has_stage layer; then
  echo
  echo "---- Stage layer: layerwise tri-support baseline ----"
  N_PAIRS_LAYER="${N_PAIRS_LAYER}" OUT_ROOT="${LAYER_TRI_ROOT}" \
    bash "${ROOT}/sh/run_layer_tri_support_parallel.sh" "${GPU0}" "${GPU1}" "${GPU2}"
fi

if has_stage ekc; then
  echo
  echo "---- Stage ekc: EKC/SSC per-layer matrix ----"
  N_PAIRS_EKC="${N_PAIRS_EKC}" OUT_ROOT="${EKC_ROOT}" \
    TRI_ROOT="${TRI_ROOT}" LAYER_TRI_ROOT="${LAYER_TRI_ROOT}" \
    bash "${ROOT}/sh/run_ekc.sh" "${GPU0}" "${GPU1}" "${GPU2}"
fi

if has_stage traj; then
  echo
  echo "---- Stage traj: trajectory analysis ----"
  cd "${ROOT}/src"
  "${PYTHON}" ekc_trajectory_analysis.py \
    --in_root  "${ROOT}/${EKC_ROOT}" \
    --out_root "${ROOT}/${TRAJ_ROOT}" \
    --schemes  "${SCHEME:-mean}" \
    --n_boot   "${N_BOOTSTRAP}" \
    --seed     "${SEED}"
fi

if has_stage tuned; then
  echo
  echo "---- Stage tuned: logit lens + linear margin lens ----"
  N_PAIRS_MAX="${N_PAIRS_EKC}" \
    bash "${ROOT}/sh/run_tuned_lens.sh" "${GPU0}" "${GPU1}" "${GPU2}"
fi

if has_stage intervention; then
  echo
  echo "---- Stage intervention: causal residual suppression ----"
  N_PAIRS_MAX="${N_PAIRS_MAX}" \
    bash "${ROOT}/sh/run_intervention.sh" "${GPU0}" "${GPU1}" "${GPU2}"
fi

if has_stage bridge; then
  echo
  echo "---- Stage bridge: bridging + dose response ----"
  N_PAIRS_MAX="${N_PAIRS_MAX}" \
    bash "${ROOT}/sh/run_bridging_dose.sh" "${GPU0}" "${GPU1}" "${GPU2}"
fi

if has_stage evdir; then
  echo
  echo "---- Stage evdir: causal evidence direction ----"
  N_PAIRS_MAX="${N_PAIRS_EKC}" \
    bash "${ROOT}/sh/run_evidence_direction.sh" "${GPU0}" "${GPU1}" "${GPU2}"
fi

echo
echo "Done. Main outputs:"
echo "  ${ROOT}/${TRI_ROOT}/<model>_<dataset>/tri_support_summary.json"
echo "  ${ROOT}/${EKC_ROOT}/<model>_<dataset>/ekc_summary.json"
echo "  ${ROOT}/${TRAJ_ROOT}/<model>_<dataset>/ekc_trajectory_summary.json"
echo "  ${ROOT}/outputs/ekc_tuned_lens/<model>_<dataset>/"
echo "  ${ROOT}/outputs/ekc_trajectory_intervention/<model>_<dataset>/"
echo "  ${ROOT}/outputs/ekc_bridging_dose/<model>_<dataset>/"
echo "  ${ROOT}/outputs/ekc_evidence_direction/<model>_<dataset>/"
