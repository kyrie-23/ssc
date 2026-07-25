#!/usr/bin/env bash
set -euo pipefail

# Full runner for rebuttal2.md experiments.
#
# Examples:
#   bash sh/run_rebuttal2.sh 0 qwen counterfact
#   EXPERIMENTS="topk_curve,long_qa" N_INTERVENTION_PAIRS=10 bash sh/run_rebuttal2.sh 0 llama counterfact
#   BASE_MODEL_NAME="Qwen/Qwen2.5-7B" EXPERIMENTS="base_instruct_audit" bash sh/run_rebuttal2.sh 0 qwen counterfact

GPU="${1:-0}"
MODEL_SHORT="${2:-qwen}"
DATASET="${3:-counterfact}"

if [[ "${GPU}" == "auto" ]]; then
  DEVICE="${DEVICE:-cuda}"
  DEVICE_MAP="${DEVICE_MAP:-auto}"
else
  export CUDA_VISIBLE_DEVICES="${GPU}"
  DEVICE="${DEVICE:-cuda}"
  DEVICE_MAP="${DEVICE_MAP:-}"
fi

case "${MODEL_SHORT}" in
  qwen)
    MODEL_NAME="${MODEL_NAME:-Qwen/Qwen2.5-7B-Instruct}"
    BASE_MODEL_NAME="${BASE_MODEL_NAME:-Qwen/Qwen2.5-7B}"
    ;;
  llama)
    MODEL_NAME="${MODEL_NAME:-meta-llama/Llama-3.1-8B-Instruct}"
    BASE_MODEL_NAME="${BASE_MODEL_NAME:-meta-llama/Llama-3.1-8B}"
    ;;
  mistral)
    MODEL_NAME="${MODEL_NAME:-mistralai/Mistral-7B-Instruct-v0.3}"
    BASE_MODEL_NAME="${BASE_MODEL_NAME:-mistralai/Mistral-7B-v0.3}"
    ;;
  *)
    if [[ -z "${MODEL_NAME:-}" ]]; then
      echo "MODEL_NAME must be set when MODEL_SHORT=${MODEL_SHORT}" >&2
      exit 2
    fi
    BASE_MODEL_NAME="${BASE_MODEL_NAME:-}"
    ;;
esac

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${OUT_DIR:-${ROOT_DIR}/outputs/rebuttal2/${MODEL_SHORT}_${DATASET}}"

cd "${ROOT_DIR}/src"

EXTRA_ARGS=()
if [[ -n "${DEVICE_MAP}" ]]; then
  EXTRA_ARGS+=(--device_map "${DEVICE_MAP}")
fi
if [[ -n "${BASE_MODEL_NAME}" ]]; then
  EXTRA_ARGS+=(--base_model_name "${BASE_MODEL_NAME}")
fi

python rebuttal2_experiments.py \
  --model_name "${MODEL_NAME}" \
  --model_short "${MODEL_SHORT}" \
  --dataset "${DATASET}" \
  --device "${DEVICE}" \
  "${EXTRA_ARGS[@]}" \
  --torch_dtype "${TORCH_DTYPE:-bfloat16}" \
  --attn_implementation "${ATTN_IMPLEMENTATION:-eager}" \
  --scheme "${SCHEME:-mean}" \
  --ekc_root "${EKC_ROOT:-${ROOT_DIR}/outputs/ekc_matrix}" \
  --traj_root "${TRAJ_ROOT:-${ROOT_DIR}/outputs/ekc_trajectory}" \
  --tri_support_root "${TRI_ROOT:-${ROOT_DIR}/outputs/tri_support_matrix}" \
  --tuned_lens_root "${TUNED_LENS_ROOT:-${ROOT_DIR}/outputs/ekc_tuned_lens}" \
  --out_dir "${OUT_DIR}" \
  --experiments "${EXPERIMENTS:-neural_collapse,topk_curve,long_qa,sentiment_paragraph,source_audit,causal_trace,base_instruct_audit}" \
  --seed "${SEED:-42}" \
  --n_nc_pairs "${N_NC_PAIRS:-200}" \
  --n_nc_intervention_pairs "${N_NC_INTERVENTION_PAIRS:-20}" \
  --nc_min_class_support "${NC_MIN_CLASS_SUPPORT:-2}" \
  --nc_train_frac "${NC_TRAIN_FRAC:-0.7}" \
  --n_intervention_pairs "${N_INTERVENTION_PAIRS:-25}" \
  --intervention_lam "${INTERVENTION_LAM:-1.0}" \
  --window_mode_for_rebuttal "${WINDOW_MODE:-evidence_peak}" \
  --topk_values "${TOPK_VALUES:-1,3,5,10,all}" \
  --short_format_max_words "${SHORT_FORMAT_MAX_WORDS:-8}" \
  --n_longqa_pairs "${N_LONGQA_PAIRS:-12}" \
  --longqa_max_new_tokens "${LONGQA_MAX_NEW_TOKENS:-96}" \
  --sentiment_candidate_file "${SENTIMENT_CANDIDATE_FILE:-}" \
  --n_sentiment_examples "${N_SENTIMENT_EXAMPLES:-12}" \
  --n_sentiment_prior_paraphrases "${N_SENTIMENT_PRIOR_PARAPHRASES:-5}" \
  --sentiment_stable_threshold "${SENTIMENT_STABLE_THRESHOLD:-4}" \
  --sentiment_max_new_tokens "${SENTIMENT_MAX_NEW_TOKENS:-96}" \
  --sentiment_intervention_topk "${SENTIMENT_INTERVENTION_TOPK:-all}" \
  --n_source_audit_facts "${N_SOURCE_AUDIT_FACTS:-25}" \
  --n_source_audit_paraphrases "${N_SOURCE_AUDIT_PARAPHRASES:-5}" \
  --source_audit_max_new_tokens "${SOURCE_AUDIT_MAX_NEW_TOKENS:-512}" \
  --n_base_instruct_facts "${N_BASE_INSTRUCT_FACTS:-100}" \
  --n_prior_paraphrases "${N_PRIOR_PARAPHRASES:-5}" \
  --stable_prior_threshold "${STABLE_PRIOR_THRESHOLD:-4}" \
  --n_causal_trace_facts "${N_CAUSAL_TRACE_FACTS:-10}" \
  --causal_components "${CAUSAL_COMPONENTS:-resid,attn,mlp}"
