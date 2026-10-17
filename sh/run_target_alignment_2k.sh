#!/usr/bin/env bash
set -uo pipefail
cd /jumbo/yaoqingyang/benjamin/ssc
mkdir -p logs
status_file=logs/target_alignment_2k_status.txt
printf 'RUNNING %s\n' "$(date -Is)" > "$status_file"
.venv/bin/python -u scripts/get_target_alignment.py --dataset hotpot --device cuda:0 > logs/target_alignment_hotpot_2k.log 2>&1 &
hotpot_pid=$!
(
 .venv/bin/python -u scripts/get_target_alignment.py --dataset 2wikimultihop --device cuda:1 > logs/target_alignment_2wiki_2k.log 2>&1 &&
 .venv/bin/python -u scripts/get_target_alignment.py --dataset musique --device cuda:1 > logs/target_alignment_musique_2k.log 2>&1
) &
other_pid=$!
hotpot_code=0
other_code=0
wait "$hotpot_pid" || hotpot_code=$?
wait "$other_pid" || other_code=$?
if (( hotpot_code != 0 || other_code != 0 )); then
 printf 'FAILED %s hotpot_exit=%s other_exit=%s\n' "$(date -Is)" "$hotpot_code" "$other_code" | tee "$status_file"
 exit 1
fi
if ! .venv/bin/python -u scripts/get_intervention_nc.py --dataset hotpot --device cuda:0 \
    --tri_jsonl nc_out/qwen_hotpot_2k/tri_responses.jsonl --load_n_pairs 6000 \
    --out_dir nc_out/qwen_hotpot_2k/intervention_nc > logs/intervention_nc_hotpot_2k.log 2>&1; then
 printf 'FAILED NC Hotpot %s\n' "$(date -Is)" | tee "$status_file"
 exit 1
fi
if ! .venv/bin/python -u scripts/get_intervention_nc.py --dataset 2wikimultihop --device cuda:1 \
    --tri_jsonl nc_out/qwen_2wikimultihop_2k/tri_responses.jsonl --load_n_pairs 6000 \
    --out_dir nc_out/qwen_2wikimultihop_2k/intervention_nc > logs/intervention_nc_2wiki_2k.log 2>&1; then
 printf 'FAILED NC 2Wiki %s\n' "$(date -Is)" | tee "$status_file"
 exit 1
fi
if ! .venv/bin/python -u scripts/get_intervention_nc.py --dataset musique --device cuda:1 \
    --tri_jsonl nc_out/qwen_musique_2k/tri_responses.jsonl --load_n_pairs 6000 \
    --out_dir nc_out/qwen_musique_2k/intervention_nc > logs/intervention_nc_musique_2k.log 2>&1; then
 printf 'FAILED NC MuSiQue %s\n' "$(date -Is)" | tee "$status_file"
 exit 1
fi
if ! .venv/bin/python -u scripts/get_target_alignment.py --dataset all --plot_only > logs/target_alignment_plot_2k.log 2>&1; then
 printf 'FAILED plotting %s\n' "$(date -Is)" | tee "$status_file"
 exit 1
fi
if ! .venv/bin/python scripts/plot_target_alignment.py > logs/target_alignment_matched_plot_2k.log 2>&1; then
 printf 'FAILED matched plotting %s\n' "$(date -Is)" | tee "$status_file"
 exit 1
fi
printf 'COMPLETE %s\nBaseline: nc_out/fig_target_alignment_matched_2k.png\nSuppression: nc_out/fig_target_suppression_matched_2k.png\n' "$(date -Is)" | tee "$status_file"
