#!/usr/bin/env bash
set -euo pipefail

# Rebuttal supplementary experiments.
#
# Examples:
#   bash sh/run_rebuttal_supplements.sh 0 qwen counterfact
#   EXPERIMENTS="balanced_probe,evidence_direction,layer_topk" \
#     N_INTERVENTION_PAIRS=10 bash sh/run_rebuttal_supplements.sh 0 llama counterfact
#
# For larger models, pass MODEL_NAME explicitly and use DEVICE_MAP=auto:
#   MODEL_NAME="your/hf-30b-or-35b-model" DEVICE_MAP=auto TORCH_DTYPE=bfloat16 \
#     bash sh/run_rebuttal_supplements.sh auto custom30b counterfact

GPU="${1:-0}"
MODEL_SHORT="${2:-qwen}"
DATASET="${3:-counterfact}"

if [[ "${GPU}" == "auto" ]]; then
  DEVICE="cuda"
  DEVICE_MAP="${DEVICE_MAP:-auto}"
else
  export CUDA_VISIBLE_DEVICES="${GPU}"
  DEVICE="${DEVICE:-cuda}"
  DEVICE_MAP="${DEVICE_MAP:-}"
fi

case "${MODEL_SHORT}" in
  qwen)
    MODEL_NAME="${MODEL_NAME:-Qwen/Qwen2.5-7B-Instruct}"
    ;;
  llama)
    MODEL_NAME="${MODEL_NAME:-meta-llama/Llama-3.1-8B-Instruct}"
    ;;
  mistral)
    MODEL_NAME="${MODEL_NAME:-mistralai/Mistral-7B-Instruct-v0.3}"
    ;;
  *)
    if [[ -z "${MODEL_NAME:-}" ]]; then
      echo "MODEL_NAME must be set when MODEL_SHORT=${MODEL_SHORT}" >&2
      exit 2
    fi
    ;;
esac

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${OUT_DIR:-${ROOT_DIR}/outputs/rebuttal_supplements/${MODEL_SHORT}_${DATASET}}"

cd "${ROOT_DIR}/src"

EXTRA_ARGS=()
if [[ -n "${DEVICE_MAP}" ]]; then
  EXTRA_ARGS+=(--device_map "${DEVICE_MAP}")
fi
if [[ -n "${NO_HIDDEN_CACHE:-}" ]]; then
  EXTRA_ARGS+=(--no-reuse_hidden_cache)
fi

python rebuttal_supplement_experiments.py \
  --model_name "${MODEL_NAME}" \
  --model_short "${MODEL_SHORT}" \
  --dataset "${DATASET}" \
  --device "${DEVICE}" \
  "${EXTRA_ARGS[@]}" \
  --torch_dtype "${TORCH_DTYPE:-bfloat16}" \
  --scheme "${SCHEME:-mean}" \
  --ekc_root "${EKC_ROOT:-${ROOT_DIR}/outputs/ekc_matrix}" \
  --traj_root "${TRAJ_ROOT:-${ROOT_DIR}/outputs/ekc_trajectory}" \
  --tri_support_root "${TRI_ROOT:-${ROOT_DIR}/outputs/tri_support_matrix}" \
  --tuned_lens_root "${TUNED_LENS_ROOT:-${ROOT_DIR}/outputs/ekc_tuned_lens}" \
  --out_dir "${OUT_DIR}" \
  --experiments "${EXPERIMENTS:-all}" \
  --seed "${SEED:-42}" \
  --n_resampling_seeds "${N_RESAMPLING_SEEDS:-8}" \
  --n_probe_per_group "${N_PROBE_PER_GROUP:-160}" \
  --n_balanced_per_group "${N_BALANCED_PER_GROUP:-80}" \
  --n_nc_pairs "${N_NC_PAIRS:-200}" \
  --n_nc_intervention_pairs "${N_NC_INTERVENTION_PAIRS:-20}" \
  --n_intervention_pairs "${N_INTERVENTION_PAIRS:-25}" \
  --intervention_lam "${INTERVENTION_LAM:-1.0}" \
  --window_mode_for_rebuttal "${WINDOW_MODE:-evidence_peak}" \
  --additive_alphas="${ADDITIVE_ALPHAS:--2,-1,-0.5,0.5,1,2}" \
  --related_top_k "${RELATED_TOP_K:-50}"
