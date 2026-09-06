#!/usr/bin/env bash
# run_scaleup.sh — larger-n rerun of the a/b prototype pipeline for one dataset.
#
# Captures s- hidden states at a low class threshold (so the a/b thresholds can
# be swept downstream without re-running the GPU work), then greedy-decodes the
# s+/s-/s0 answers for the behavioural labels.
#
# Usage:  DS=hotpot GPU=6 N=6000 bash sh/run_scaleup.sh

set -euo pipefail

DS="${DS:?set DS=hotpot|2wikimultihop|musique}"
GPU="${GPU:-6}"
N="${N:-6000}"
MPC="${MPC:-2}"          # capture-stage threshold; keep low, filter later
OUT="nc_out/qwen_${DS}_${N}"
PY="${PY:-.venv/bin/python}"

export HF_HOME=/jumbo/lisp/f007twf/tmp/hf_cache
export CUDA_VISIBLE_DEVICES="${GPU}"

echo "[$(date +%H:%M:%S)] $DS  n_pairs=$N  min_per_class=$MPC  gpu=$GPU -> $OUT"

"$PY" scripts/get_nc.py \
    --model_name Qwen/Qwen2.5-7B-Instruct \
    --dataset "$DS" \
    --n_pairs "$N" \
    --min_per_class "$MPC" \
    --save_hidden \
    --out_dir "$OUT"

echo "[$(date +%H:%M:%S)] $DS capture done; generating responses"

"$PY" scripts/gen_responses.py \
    --run_dir "$OUT" \
    --dataset "$DS" \
    --n_pairs "$N"

echo "[$(date +%H:%M:%S)] $DS complete"
