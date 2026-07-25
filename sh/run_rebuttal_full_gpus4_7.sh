#!/usr/bin/env bash
# Full rebuttal/rebuttal2 runner on 7B instruct models.
#
# This merges the rebuttal.md and rebuttal2.md experimental suites and runs
# llama/qwen/mistral over:
#   hotpot, 2wikimultihop, musique, counterfact, knowledge_conflict
#
# Defaults use GPUs 4-7 and intentionally exclude all 30B/model30b runs.
#
# Usage:
#   bash sh/run_rebuttal_full_gpus4_7.sh
#
# Common overrides:
#   GPUS="4 5 6 7" MODELS="llama qwen mistral" \
#   DATASETS="hotpot 2wikiqa musique counterfact conflictqa" \
#     bash sh/run_rebuttal_full_gpus4_7.sh
#
#   FORCE=1 bash sh/run_rebuttal_full_gpus4_7.sh
#   RUN_MAIN_CACHES=0 RUN_REBUTTAL1=1 RUN_REBUTTAL2=1 \
#     bash sh/run_rebuttal_full_gpus4_7.sh
#
# Final summary:
#   outputs/rebuttal_full/rebuttal_full_summary.md

set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

PYTHON="${PYTHON:-python}"
GPUS_RAW="${GPUS:-4 5 6 7}"
MODELS_RAW="${MODELS:-llama qwen mistral}"
DATASETS_RAW="${DATASETS:-hotpot 2wikimultihop musique counterfact knowledge_conflict}"

RUN_MAIN_CACHES="${RUN_MAIN_CACHES:-1}"
RUN_TUNED_LENS="${RUN_TUNED_LENS:-1}"
RUN_REBUTTAL1="${RUN_REBUTTAL1:-1}"
RUN_REBUTTAL2="${RUN_REBUTTAL2:-1}"
FORCE="${FORCE:-0}"

SEED="${SEED:-42}"
TORCH_DTYPE="${TORCH_DTYPE:-bfloat16}"
ATTN_IMPLEMENTATION="${ATTN_IMPLEMENTATION:-eager}"
SCHEME="${SCHEME:-mean}"

N_PAIRS_TRI="${N_PAIRS_TRI:-${N_PAIRS:-500}}"
N_PAIRS_LAYER="${N_PAIRS_LAYER:-200}"
N_PAIRS_EKC="${N_PAIRS_EKC:-200}"
N_BOOTSTRAP="${N_BOOTSTRAP:-500}"
TRI_SUPPORT_SEED="${TRI_SUPPORT_SEED:-12345}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-48}"
LOAD_N_PAIRS="${LOAD_N_PAIRS:-0}"

# Current GPU 4-7 pool often has a persistent memory holder, so keep long
# multi-hop prompts below the auto 4k/6k lengths unless explicitly overridden.
MAX_LEN_HOTPOT="${MAX_LEN_HOTPOT:-3072}"
MAX_LEN_2WIKI="${MAX_LEN_2WIKI:-3072}"
MAX_LEN_MUSIQUE="${MAX_LEN_MUSIQUE:-3072}"
MAX_LEN_MISTRAL_HOTPOT="${MAX_LEN_MISTRAL_HOTPOT:-${MAX_LEN_HOTPOT}}"
MAX_LEN_MISTRAL_2WIKI="${MAX_LEN_MISTRAL_2WIKI:-${MAX_LEN_2WIKI}}"
MAX_LEN_MISTRAL_MUSIQUE="${MAX_LEN_MISTRAL_MUSIQUE:-3072}"
MAX_LEN_COUNTERFACT="${MAX_LEN_COUNTERFACT:-2048}"
MAX_LEN_KNOWLEDGE_CONFLICT="${MAX_LEN_KNOWLEDGE_CONFLICT:-2048}"

# Larger defaults for prototype diagnostics to increase C/C_recollapse support.
N_NC_PAIRS="${N_NC_PAIRS:-500}"
N_NC_INTERVENTION_PAIRS="${N_NC_INTERVENTION_PAIRS:-60}"
NC_MIN_CLASS_SUPPORT="${NC_MIN_CLASS_SUPPORT:-2}"
NC_TRAIN_FRAC="${NC_TRAIN_FRAC:-0.7}"

N_PROBE_PER_GROUP="${N_PROBE_PER_GROUP:-220}"
N_BALANCED_PER_GROUP="${N_BALANCED_PER_GROUP:-120}"
N_RESAMPLING_SEEDS="${N_RESAMPLING_SEEDS:-8}"
N_INTERVENTION_PAIRS="${N_INTERVENTION_PAIRS:-60}"
INTERVENTION_LAM="${INTERVENTION_LAM:-1.0}"
WINDOW_MODE="${WINDOW_MODE:-evidence_peak}"

TOPK_VALUES="${TOPK_VALUES:-1,3,5,10,all}"
N_LONGQA_PAIRS="${N_LONGQA_PAIRS:-20}"
LONGQA_MAX_NEW_TOKENS="${LONGQA_MAX_NEW_TOKENS:-96}"
N_SENTIMENT_EXAMPLES="${N_SENTIMENT_EXAMPLES:-12}"
N_SENTIMENT_PRIOR_PARAPHRASES="${N_SENTIMENT_PRIOR_PARAPHRASES:-5}"
SENTIMENT_STABLE_THRESHOLD="${SENTIMENT_STABLE_THRESHOLD:-4}"
SENTIMENT_MAX_NEW_TOKENS="${SENTIMENT_MAX_NEW_TOKENS:-96}"
SENTIMENT_INTERVENTION_TOPK="${SENTIMENT_INTERVENTION_TOPK:-all}"
N_SOURCE_AUDIT_FACTS="${N_SOURCE_AUDIT_FACTS:-25}"
N_SOURCE_AUDIT_PARAPHRASES="${N_SOURCE_AUDIT_PARAPHRASES:-5}"
SOURCE_AUDIT_MAX_NEW_TOKENS="${SOURCE_AUDIT_MAX_NEW_TOKENS:-512}"
N_BASE_INSTRUCT_FACTS="${N_BASE_INSTRUCT_FACTS:-100}"
N_PRIOR_PARAPHRASES="${N_PRIOR_PARAPHRASES:-5}"
STABLE_PRIOR_THRESHOLD="${STABLE_PRIOR_THRESHOLD:-4}"
N_CAUSAL_TRACE_FACTS="${N_CAUSAL_TRACE_FACTS:-10}"
CAUSAL_COMPONENTS="${CAUSAL_COMPONENTS:-resid,attn,mlp}"

REBUTTAL1_EXPERIMENTS="${REBUTTAL1_EXPERIMENTS:-all}"
REBUTTAL2_EXPERIMENTS="${REBUTTAL2_EXPERIMENTS:-neural_collapse,topk_curve,long_qa,sentiment_paragraph,source_audit,causal_trace,base_instruct_audit}"

TRI_ROOT="${TRI_ROOT:-outputs/tri_support_matrix}"
LAYER_TRI_ROOT="${LAYER_TRI_ROOT:-outputs/layer_tri_support}"
EKC_ROOT="${EKC_ROOT:-outputs/ekc_matrix}"
TRAJ_ROOT="${TRAJ_ROOT:-outputs/ekc_trajectory}"
TUNED_LENS_ROOT="${TUNED_LENS_ROOT:-outputs/ekc_tuned_lens}"
FULL_ROOT="${FULL_ROOT:-outputs/rebuttal_full}"
REBUTTAL1_ROOT="${REBUTTAL1_ROOT:-${FULL_ROOT}/rebuttal_supplements}"
REBUTTAL2_ROOT="${REBUTTAL2_ROOT:-${FULL_ROOT}/rebuttal2}"
LOG_ROOT="${LOG_ROOT:-${FULL_ROOT}/logs}"

mkdir -p "${LOG_ROOT}" "${REBUTTAL1_ROOT}" "${REBUTTAL2_ROOT}"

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

MODEL_NAMES_llama="meta-llama/Llama-3.1-8B-Instruct"
MODEL_NAMES_qwen="Qwen/Qwen2.5-7B-Instruct"
MODEL_NAMES_mistral="mistralai/Mistral-7B-Instruct-v0.3"
BASE_MODEL_NAMES_llama="meta-llama/Llama-3.1-8B"
BASE_MODEL_NAMES_qwen="Qwen/Qwen2.5-7B"
BASE_MODEL_NAMES_mistral="mistralai/Mistral-7B-v0.3"

model_name() {
  case "$1" in
    llama) echo "${LLAMA_MODEL_NAME:-${MODEL_NAMES_llama}}" ;;
    qwen) echo "${QWEN_MODEL_NAME:-${MODEL_NAMES_qwen}}" ;;
    mistral) echo "${MISTRAL_MODEL_NAME:-${MODEL_NAMES_mistral}}" ;;
    *) echo ""; return 1 ;;
  esac
}

base_model_name() {
  case "$1" in
    llama) echo "${LLAMA_BASE_MODEL_NAME:-${BASE_MODEL_NAMES_llama}}" ;;
    qwen) echo "${QWEN_BASE_MODEL_NAME:-${BASE_MODEL_NAMES_qwen}}" ;;
    mistral) echo "${MISTRAL_BASE_MODEL_NAME:-${BASE_MODEL_NAMES_mistral}}" ;;
    *) echo "" ;;
  esac
}

max_len_for() {
  local model="$1"
  local dataset="$2"
  case "${dataset}" in
    counterfact) echo "${MAX_LEN_COUNTERFACT}" ;;
    knowledge_conflict) echo "${MAX_LEN_KNOWLEDGE_CONFLICT}" ;;
    musique)
      if [[ "${model}" == "mistral" ]]; then
        echo "${MAX_LEN_MISTRAL_MUSIQUE}"
      else
        echo "${MAX_LEN_MUSIQUE}"
      fi
      ;;
    hotpot)
      if [[ "${model}" == "mistral" ]]; then
        echo "${MAX_LEN_MISTRAL_HOTPOT}"
      else
        echo "${MAX_LEN_HOTPOT}"
      fi
      ;;
    2wikimultihop)
      if [[ "${model}" == "mistral" ]]; then
        echo "${MAX_LEN_MISTRAL_2WIKI}"
      else
        echo "${MAX_LEN_2WIKI}"
      fi
      ;;
    *) echo "${MAX_LEN_HOTPOT}" ;;
  esac
}

read -r -a GPUS <<< "${GPUS_RAW}"
read -r -a MODELS_IN <<< "${MODELS_RAW}"
read -r -a DATASETS_IN <<< "${DATASETS_RAW}"

MODELS=()
for m in "${MODELS_IN[@]}"; do
  case "${m}" in
    llama|qwen|mistral) MODELS+=("${m}") ;;
    model30b|custom30b|30b)
      echo "[config] skipping disallowed 30B model alias: ${m}"
      ;;
    *) echo "[config] unknown model '${m}', skipping" ;;
  esac
done

DATASETS=()
for d in "${DATASETS_IN[@]}"; do
  nd="$(normalize_dataset "${d}")"
  DATASETS+=("${nd}")
done

if [[ "${#GPUS[@]}" -lt 1 ]]; then
  echo "No GPUs supplied via GPUS." >&2
  exit 2
fi
if [[ "${#MODELS[@]}" -lt 1 || "${#DATASETS[@]}" -lt 1 ]]; then
  echo "No model/dataset work to run." >&2
  exit 2
fi

echo "=================================================================="
echo "  Full rebuttal + rebuttal2 runner"
echo "  GPUs     : ${GPUS[*]}"
echo "  Models   : ${MODELS[*]}   (30B excluded)"
echo "  Datasets : ${DATASETS[*]}"
echo "  Full root: ${FULL_ROOT}"
echo "  FORCE    : ${FORCE}"
echo "=================================================================="

FAILURES=0
PIDS=()

run_with_log() {
  local log="$1"
  shift
  mkdir -p "$(dirname "${log}")"
  echo "[cmd] $*" | tee "${log}"
  (
    set -o pipefail
    "$@" 2>&1 | tee -a "${log}"
  )
}

run_if_needed() {
  local output="$1"
  local log="$2"
  shift 2
  if [[ "${FORCE}" != "1" && -s "${output}" ]]; then
    echo "[skip] exists: ${output}" | tee "${log}"
    return 0
  fi
  run_with_log "${log}" "$@"
}

gpu_fifo="$(mktemp -u "${LOG_ROOT}/gpu_fifo.XXXXXX")"
mkfifo "${gpu_fifo}"
exec 9<>"${gpu_fifo}"
rm -f "${gpu_fifo}"
for gpu in "${GPUS[@]}"; do
  printf '%s\n' "${gpu}" >&9
done

schedule() {
  local label="$1"
  shift
  local gpu
  read -r gpu <&9
  (
    set +e
    echo "[start][${label}] GPU ${gpu}"
    CUDA_VISIBLE_DEVICES="${gpu}" "$@"
    status=$?
    if [[ "${status}" -eq 0 ]]; then
      echo "[done][${label}]"
    else
      echo "[fail][${label}] exit=${status}" >&2
    fi
    printf '%s\n' "${gpu}" >&9
    exit "${status}"
  ) &
  PIDS+=("$!")
}

wait_stage() {
  local stage="$1"
  local status pid
  status=0
  for pid in "${PIDS[@]}"; do
    if wait "${pid}"; then
      true
    else
      status=1
      FAILURES=$((FAILURES + 1))
    fi
  done
  PIDS=()
  if [[ "${status}" -ne 0 ]]; then
    echo "[stage][${stage}] completed with failures"
  else
    echo "[stage][${stage}] OK"
  fi
}

cell_prereqs_ready() {
  local cell="$1"
  [[ -s "${EKC_ROOT}/${cell}/ekc_per_pair.npz" \
    && -s "${TRAJ_ROOT}/${cell}/ekc_trajectory_per_pair.npz" \
    && -s "${TRI_ROOT}/${cell}/tri_support_per_pair.jsonl" ]]
}

run_tri_cell() {
  local model="$1" dataset="$2" gpu="$3"
  local full cell out log maxlen
  full="$(model_name "${model}")"
  cell="${model}_${dataset}"
  out="${TRI_ROOT}/${cell}/tri_support_per_pair.jsonl"
  log="${LOG_ROOT}/01_tri_${cell}.log"
  maxlen="$(max_len_for "${model}" "${dataset}")"
  run_if_needed "${out}" "${log}" "${PYTHON}" src/tri_support_scc.py \
    --model_name "${full}" \
    --model_short "${model}" \
    --dataset "${dataset}" \
    --device cuda \
    --torch_dtype "${TORCH_DTYPE}" \
    --n_pairs "${N_PAIRS_TRI}" \
    --max_new_tokens "${MAX_NEW_TOKENS}" \
    --max_length "${maxlen}" \
    --seed "${SEED}" \
    --out_dir "${TRI_ROOT}"
}

run_layer_cell() {
  local model="$1" dataset="$2" gpu="$3"
  local full cell out log maxlen
  full="$(model_name "${model}")"
  cell="${model}_${dataset}"
  out="${LAYER_TRI_ROOT}/${cell}/layer_tri_support_per_pair.jsonl"
  log="${LOG_ROOT}/02_layer_${cell}.log"
  maxlen="$(max_len_for "${model}" "${dataset}")"
  run_if_needed "${out}" "${log}" "${PYTHON}" src/layer_tri_support.py \
    --model_name "${full}" \
    --model_short "${model}" \
    --dataset "${dataset}" \
    --device cuda \
    --torch_dtype "${TORCH_DTYPE}" \
    --n_pairs "${N_PAIRS_LAYER}" \
    --max_length "${maxlen}" \
    --seed "${SEED}" \
    --out_dir "${LAYER_TRI_ROOT}"
}

run_ekc_cell() {
  local model="$1" dataset="$2" gpu="$3"
  local full cell out log tri_jsonl layer_jsonl maxlen load_flag=() layer_flag=()
  full="$(model_name "${model}")"
  cell="${model}_${dataset}"
  out="${EKC_ROOT}/${cell}/ekc_per_pair.npz"
  log="${LOG_ROOT}/03_ekc_${cell}.log"
  tri_jsonl="${TRI_ROOT}/${cell}/tri_support_per_pair.jsonl"
  layer_jsonl="${LAYER_TRI_ROOT}/${cell}/layer_tri_support_per_pair.jsonl"
  maxlen="$(max_len_for "${model}" "${dataset}")"
  if [[ "${LOAD_N_PAIRS}" != "0" ]]; then
    load_flag=(--load_n_pairs "${LOAD_N_PAIRS}")
  fi
  if [[ -s "${layer_jsonl}" ]]; then
    layer_flag=(--layer_tri_support_jsonl "${layer_jsonl}")
  fi
  if [[ ! -s "${tri_jsonl}" ]]; then
    echo "[skip][EKC][${cell}] missing ${tri_jsonl}" | tee "${log}"
    return 1
  fi
  run_if_needed "${out}" "${log}" "${PYTHON}" src/evidence_knowledge_competition.py \
    --model_name "${full}" \
    --model_short "${model}" \
    --dataset "${dataset}" \
    --device cuda \
    --torch_dtype "${TORCH_DTYPE}" \
    --n_pairs "${N_PAIRS_EKC}" \
    --max_length "${maxlen}" \
    --seed "${SEED}" \
    --tri_support_seed "${TRI_SUPPORT_SEED}" \
    --n_bootstrap "${N_BOOTSTRAP}" \
    --out_dir "${EKC_ROOT}" \
    "${load_flag[@]}" \
    --reuse_tri_support_jsonl "${tri_jsonl}" \
    "${layer_flag[@]}"
}

run_tuned_cell() {
  local model="$1" dataset="$2" gpu="$3"
  local full cell out log
  full="$(model_name "${model}")"
  cell="${model}_${dataset}"
  out="${TUNED_LENS_ROOT}/${cell}/tuned_lens_probes.npz"
  log="${LOG_ROOT}/05_tuned_${cell}.log"
  if ! cell_prereqs_ready "${cell}"; then
    echo "[skip][TL][${cell}] missing EKC/trajectory/tri prerequisites" | tee "${log}"
    return 1
  fi
  run_if_needed "${out}" "${log}" "${PYTHON}" src/ekc_tuned_lens.py \
    --model_name "${full}" \
    --model_short "${model}" \
    --dataset "${dataset}" \
    --device cuda \
    --torch_dtype "${TORCH_DTYPE}" \
    --ekc_root "${EKC_ROOT}" \
    --traj_root "${TRAJ_ROOT}" \
    --tri_support_root "${TRI_ROOT}" \
    --out_dir "${TUNED_LENS_ROOT}/${cell}" \
    --scheme "${SCHEME}" \
    --n_pairs_max "${N_PAIRS_EKC}" \
    --seed "${SEED}"
}

run_traj_cell() {
  local model="$1" dataset="$2"
  local cell out log npz
  cell="${model}_${dataset}"
  npz="${EKC_ROOT}/${cell}/ekc_per_pair.npz"
  out="${TRAJ_ROOT}/${cell}/ekc_trajectory_per_pair.npz"
  log="${LOG_ROOT}/04_traj_${cell}.log"
  if [[ ! -s "${npz}" ]]; then
    echo "[skip][TRAJ][${cell}] missing ${npz}" | tee "${log}"
    return 1
  fi
  run_if_needed "${out}" "${log}" "${PYTHON}" src/ekc_trajectory_analysis.py \
    --npz "${npz}" \
    --out_dir "${TRAJ_ROOT}/${cell}" \
    --schemes "${SCHEME}" \
    --n_boot "${N_BOOTSTRAP}" \
    --seed "${SEED}"
}

run_rebuttal1_cell() {
  local model="$1" dataset="$2" gpu="$3"
  local full cell out log maxlen
  full="$(model_name "${model}")"
  cell="${model}_${dataset}"
  out="${REBUTTAL1_ROOT}/${cell}/rebuttal_supplements_manifest.json"
  log="${LOG_ROOT}/06_rebuttal1_${cell}.log"
  maxlen="$(max_len_for "${model}" "${dataset}")"
  if ! cell_prereqs_ready "${cell}"; then
    echo "[skip][R1][${cell}] missing EKC/trajectory/tri prerequisites" | tee "${log}"
    return 1
  fi
  run_if_needed "${out}" "${log}" "${PYTHON}" src/rebuttal_supplement_experiments.py \
    --model_name "${full}" \
    --model_short "${model}" \
    --dataset "${dataset}" \
    --device cuda \
    --torch_dtype "${TORCH_DTYPE}" \
    --attn_implementation "${ATTN_IMPLEMENTATION}" \
    --max_length "${maxlen}" \
    --scheme "${SCHEME}" \
    --ekc_root "${EKC_ROOT}" \
    --traj_root "${TRAJ_ROOT}" \
    --tri_support_root "${TRI_ROOT}" \
    --tuned_lens_root "${TUNED_LENS_ROOT}" \
    --out_dir "${REBUTTAL1_ROOT}/${cell}" \
    --experiments "${REBUTTAL1_EXPERIMENTS}" \
    --seed "${SEED}" \
    --n_resampling_seeds "${N_RESAMPLING_SEEDS}" \
    --n_probe_per_group "${N_PROBE_PER_GROUP}" \
    --n_balanced_per_group "${N_BALANCED_PER_GROUP}" \
    --n_nc_pairs "${N_NC_PAIRS}" \
    --n_nc_intervention_pairs "${N_NC_INTERVENTION_PAIRS}" \
    --nc_min_class_support "${NC_MIN_CLASS_SUPPORT}" \
    --n_intervention_pairs "${N_INTERVENTION_PAIRS}" \
    --intervention_lam "${INTERVENTION_LAM}" \
    --window_mode_for_rebuttal "${WINDOW_MODE}" \
    --additive_alphas="${ADDITIVE_ALPHAS:--2,-1,-0.5,0.5,1,2}" \
    --related_top_k "${RELATED_TOP_K:-50}"
}

run_rebuttal2_cell() {
  local model="$1" dataset="$2" gpu="$3"
  local full base cell out log maxlen
  full="$(model_name "${model}")"
  base="$(base_model_name "${model}")"
  cell="${model}_${dataset}"
  out="${REBUTTAL2_ROOT}/${cell}/rebuttal2_manifest.json"
  log="${LOG_ROOT}/07_rebuttal2_${cell}.log"
  maxlen="$(max_len_for "${model}" "${dataset}")"
  if ! cell_prereqs_ready "${cell}"; then
    echo "[skip][R2][${cell}] missing EKC/trajectory/tri prerequisites" | tee "${log}"
    return 1
  fi
  run_if_needed "${out}" "${log}" "${PYTHON}" src/rebuttal2_experiments.py \
    --model_name "${full}" \
    --model_short "${model}" \
    --base_model_name "${base}" \
    --dataset "${dataset}" \
    --device cuda \
    --torch_dtype "${TORCH_DTYPE}" \
    --attn_implementation "${ATTN_IMPLEMENTATION}" \
    --max_length "${maxlen}" \
    --scheme "${SCHEME}" \
    --ekc_root "${EKC_ROOT}" \
    --traj_root "${TRAJ_ROOT}" \
    --tri_support_root "${TRI_ROOT}" \
    --tuned_lens_root "${TUNED_LENS_ROOT}" \
    --out_dir "${REBUTTAL2_ROOT}/${cell}" \
    --experiments "${REBUTTAL2_EXPERIMENTS}" \
    --seed "${SEED}" \
    --n_nc_pairs "${N_NC_PAIRS}" \
    --n_nc_intervention_pairs "${N_NC_INTERVENTION_PAIRS}" \
    --nc_min_class_support "${NC_MIN_CLASS_SUPPORT}" \
    --nc_train_frac "${NC_TRAIN_FRAC}" \
    --n_intervention_pairs "${N_INTERVENTION_PAIRS}" \
    --intervention_lam "${INTERVENTION_LAM}" \
    --window_mode_for_rebuttal "${WINDOW_MODE}" \
    --topk_values "${TOPK_VALUES}" \
    --n_longqa_pairs "${N_LONGQA_PAIRS}" \
    --longqa_max_new_tokens "${LONGQA_MAX_NEW_TOKENS}" \
    --n_sentiment_examples "${N_SENTIMENT_EXAMPLES}" \
    --n_sentiment_prior_paraphrases "${N_SENTIMENT_PRIOR_PARAPHRASES}" \
    --sentiment_stable_threshold "${SENTIMENT_STABLE_THRESHOLD}" \
    --sentiment_max_new_tokens "${SENTIMENT_MAX_NEW_TOKENS}" \
    --sentiment_intervention_topk "${SENTIMENT_INTERVENTION_TOPK}" \
    --n_source_audit_facts "${N_SOURCE_AUDIT_FACTS}" \
    --n_source_audit_paraphrases "${N_SOURCE_AUDIT_PARAPHRASES}" \
    --source_audit_max_new_tokens "${SOURCE_AUDIT_MAX_NEW_TOKENS}" \
    --n_base_instruct_facts "${N_BASE_INSTRUCT_FACTS}" \
    --n_prior_paraphrases "${N_PRIOR_PARAPHRASES}" \
    --stable_prior_threshold "${STABLE_PRIOR_THRESHOLD}" \
    --n_causal_trace_facts "${N_CAUSAL_TRACE_FACTS}" \
    --causal_components "${CAUSAL_COMPONENTS}"
}

for_each_cell_schedule() {
  local stage="$1"
  local fn="$2"
  PIDS=()
  for model in "${MODELS[@]}"; do
    for dataset in "${DATASETS[@]}"; do
      schedule "${stage}:${model}_${dataset}" bash -c \
        "$(declare -f model_name base_model_name max_len_for run_with_log run_if_needed cell_prereqs_ready "${fn}"); \
          ROOT='${ROOT}'; PYTHON='${PYTHON}'; TORCH_DTYPE='${TORCH_DTYPE}'; ATTN_IMPLEMENTATION='${ATTN_IMPLEMENTATION}'; SCHEME='${SCHEME}'; \
          TRI_ROOT='${TRI_ROOT}'; LAYER_TRI_ROOT='${LAYER_TRI_ROOT}'; EKC_ROOT='${EKC_ROOT}'; TRAJ_ROOT='${TRAJ_ROOT}'; TUNED_LENS_ROOT='${TUNED_LENS_ROOT}'; \
          REBUTTAL1_ROOT='${REBUTTAL1_ROOT}'; REBUTTAL2_ROOT='${REBUTTAL2_ROOT}'; LOG_ROOT='${LOG_ROOT}'; FORCE='${FORCE}'; \
          SEED='${SEED}'; N_PAIRS_TRI='${N_PAIRS_TRI}'; N_PAIRS_LAYER='${N_PAIRS_LAYER}'; N_PAIRS_EKC='${N_PAIRS_EKC}'; \
          N_BOOTSTRAP='${N_BOOTSTRAP}'; TRI_SUPPORT_SEED='${TRI_SUPPORT_SEED}'; MAX_NEW_TOKENS='${MAX_NEW_TOKENS}'; LOAD_N_PAIRS='${LOAD_N_PAIRS}'; \
          MAX_LEN_HOTPOT='${MAX_LEN_HOTPOT}'; MAX_LEN_2WIKI='${MAX_LEN_2WIKI}'; MAX_LEN_MUSIQUE='${MAX_LEN_MUSIQUE}'; \
          MAX_LEN_MISTRAL_HOTPOT='${MAX_LEN_MISTRAL_HOTPOT}'; MAX_LEN_MISTRAL_2WIKI='${MAX_LEN_MISTRAL_2WIKI}'; MAX_LEN_MISTRAL_MUSIQUE='${MAX_LEN_MISTRAL_MUSIQUE}'; \
          MAX_LEN_COUNTERFACT='${MAX_LEN_COUNTERFACT}'; MAX_LEN_KNOWLEDGE_CONFLICT='${MAX_LEN_KNOWLEDGE_CONFLICT}'; \
          N_NC_PAIRS='${N_NC_PAIRS}'; N_NC_INTERVENTION_PAIRS='${N_NC_INTERVENTION_PAIRS}'; NC_MIN_CLASS_SUPPORT='${NC_MIN_CLASS_SUPPORT}'; NC_TRAIN_FRAC='${NC_TRAIN_FRAC}'; \
          N_PROBE_PER_GROUP='${N_PROBE_PER_GROUP}'; N_BALANCED_PER_GROUP='${N_BALANCED_PER_GROUP}'; N_RESAMPLING_SEEDS='${N_RESAMPLING_SEEDS}'; \
          N_INTERVENTION_PAIRS='${N_INTERVENTION_PAIRS}'; INTERVENTION_LAM='${INTERVENTION_LAM}'; WINDOW_MODE='${WINDOW_MODE}'; \
          REBUTTAL1_EXPERIMENTS='${REBUTTAL1_EXPERIMENTS}'; REBUTTAL2_EXPERIMENTS='${REBUTTAL2_EXPERIMENTS}'; \
          TOPK_VALUES='${TOPK_VALUES}'; N_LONGQA_PAIRS='${N_LONGQA_PAIRS}'; LONGQA_MAX_NEW_TOKENS='${LONGQA_MAX_NEW_TOKENS}'; \
          N_SENTIMENT_EXAMPLES='${N_SENTIMENT_EXAMPLES}'; N_SENTIMENT_PRIOR_PARAPHRASES='${N_SENTIMENT_PRIOR_PARAPHRASES}'; SENTIMENT_STABLE_THRESHOLD='${SENTIMENT_STABLE_THRESHOLD}'; \
          SENTIMENT_MAX_NEW_TOKENS='${SENTIMENT_MAX_NEW_TOKENS}'; SENTIMENT_INTERVENTION_TOPK='${SENTIMENT_INTERVENTION_TOPK}'; \
          N_SOURCE_AUDIT_FACTS='${N_SOURCE_AUDIT_FACTS}'; N_SOURCE_AUDIT_PARAPHRASES='${N_SOURCE_AUDIT_PARAPHRASES}'; SOURCE_AUDIT_MAX_NEW_TOKENS='${SOURCE_AUDIT_MAX_NEW_TOKENS}'; \
          N_BASE_INSTRUCT_FACTS='${N_BASE_INSTRUCT_FACTS}'; N_PRIOR_PARAPHRASES='${N_PRIOR_PARAPHRASES}'; STABLE_PRIOR_THRESHOLD='${STABLE_PRIOR_THRESHOLD}'; \
          N_CAUSAL_TRACE_FACTS='${N_CAUSAL_TRACE_FACTS}'; CAUSAL_COMPONENTS='${CAUSAL_COMPONENTS}'; ADDITIVE_ALPHAS='${ADDITIVE_ALPHAS:--2,-1,-0.5,0.5,1,2}'; RELATED_TOP_K='${RELATED_TOP_K:-50}'; \
          LLAMA_MODEL_NAME='${LLAMA_MODEL_NAME:-}'; QWEN_MODEL_NAME='${QWEN_MODEL_NAME:-}'; MISTRAL_MODEL_NAME='${MISTRAL_MODEL_NAME:-}'; \
          LLAMA_BASE_MODEL_NAME='${LLAMA_BASE_MODEL_NAME:-}'; QWEN_BASE_MODEL_NAME='${QWEN_BASE_MODEL_NAME:-}'; MISTRAL_BASE_MODEL_NAME='${MISTRAL_BASE_MODEL_NAME:-}'; \
          MODEL_NAMES_llama='${MODEL_NAMES_llama}'; MODEL_NAMES_qwen='${MODEL_NAMES_qwen}'; MODEL_NAMES_mistral='${MODEL_NAMES_mistral}'; \
          BASE_MODEL_NAMES_llama='${BASE_MODEL_NAMES_llama}'; BASE_MODEL_NAMES_qwen='${BASE_MODEL_NAMES_qwen}'; BASE_MODEL_NAMES_mistral='${BASE_MODEL_NAMES_mistral}'; \
          cd '${ROOT}'; ${fn} '${model}' '${dataset}' \"\${CUDA_VISIBLE_DEVICES}\""
    done
  done
  wait_stage "${stage}"
}

if [[ "${RUN_MAIN_CACHES}" == "1" ]]; then
  echo
  echo "---- Stage 1/7: tri-support caches ----"
  for_each_cell_schedule "tri" run_tri_cell

  echo
  echo "---- Stage 2/7: layer tri-support caches ----"
  for_each_cell_schedule "layer" run_layer_cell

  echo
  echo "---- Stage 3/7: EKC matrices ----"
  for_each_cell_schedule "ekc" run_ekc_cell

  echo
  echo "---- Stage 4/7: trajectory analysis ----"
  for model in "${MODELS[@]}"; do
    for dataset in "${DATASETS[@]}"; do
      run_traj_cell "${model}" "${dataset}" || FAILURES=$((FAILURES + 1))
    done
  done
fi

if [[ "${RUN_TUNED_LENS}" == "1" ]]; then
  echo
  echo "---- Stage 5/7: tuned lens probes ----"
  for_each_cell_schedule "tuned" run_tuned_cell
fi

if [[ "${RUN_REBUTTAL1}" == "1" ]]; then
  echo
  echo "---- Stage 6/7: rebuttal.md supplement experiments ----"
  for_each_cell_schedule "rebuttal1" run_rebuttal1_cell
fi

if [[ "${RUN_REBUTTAL2}" == "1" ]]; then
  echo
  echo "---- Stage 7/7: rebuttal2.md experiments ----"
  for_each_cell_schedule "rebuttal2" run_rebuttal2_cell
fi

echo
echo "---- Final summary ----"
summary_log="${LOG_ROOT}/08_summary.log"
run_with_log "${summary_log}" "${PYTHON}" src/summarize_rebuttal_full.py \
  --models "${MODELS[*]}" \
  --datasets "${DATASETS[*]}" \
  --rebuttal1_root "${REBUTTAL1_ROOT}" \
  --rebuttal2_root "${REBUTTAL2_ROOT}" \
  --tri_root "${TRI_ROOT}" \
  --ekc_root "${EKC_ROOT}" \
  --traj_root "${TRAJ_ROOT}" \
  --out_md "${FULL_ROOT}/rebuttal_full_summary.md" || FAILURES=$((FAILURES + 1))

exec 9>&-

echo
echo "=================================================================="
if [[ "${FAILURES}" -eq 0 ]]; then
  echo "  Full rebuttal run complete."
else
  echo "  Full rebuttal run completed with ${FAILURES} failed/skipped jobs."
fi
echo "  Summary: ${FULL_ROOT}/rebuttal_full_summary.md"
echo "  Logs   : ${LOG_ROOT}"
echo "=================================================================="

exit "${FAILURES}"
