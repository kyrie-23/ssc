#!/usr/bin/env bash
# Overnight paired fixed-prototype experiment. PI suppression source is unchanged.
set -uo pipefail
cd /jumbo/yaoqingyang/benjamin/ssc
mkdir -p logs
status_file=logs/intervention_2k_status.txt
printf 'RUNNING %s\n' "$(date -Is)" > "$status_file"
.venv/bin/python -u scripts/get_intervention_alignment.py --dataset hotpot --device cuda:0 --resume > logs/intervention_alignment_hotpot_2k.log 2>&1 &
hotpot_pid=$!
(
    .venv/bin/python -u scripts/get_intervention_alignment.py --dataset 2wikimultihop --device cuda:1 --resume > logs/intervention_alignment_2wiki_2k.log 2>&1 &&
    .venv/bin/python -u scripts/get_intervention_alignment.py --dataset musique --device cuda:1 --resume > logs/intervention_alignment_musique_2k.log 2>&1
) &
other_pid=$!
hotpot_code=0
other_code=0
wait "$hotpot_pid" || hotpot_code=$?
wait "$other_pid" || other_code=$?
if (( hotpot_code != 0 || other_code != 0 )); then
    printf 'FAILED %s hotpot_exit=%s other_exit=%s; inspect per-dataset logs\n' "$(date -Is)" "$hotpot_code" "$other_code" | tee "$status_file"
    exit 1
fi
if ! .venv/bin/python -u scripts/get_intervention_alignment.py --dataset all --plot_only > logs/intervention_alignment_plot_2k.log 2>&1; then
    printf 'FAILED plotting %s; inspect logs/intervention_alignment_plot_2k.log\n' "$(date -Is)" | tee "$status_file"
    exit 1
fi
# Remove only the superseded files from the previous Hotpot alignment pipeline.
.venv/bin/python - <<'PY'
from pathlib import Path
import json
root=Path('nc_out')
manifest=root/'cleanup_2k.json'
removed=json.loads(manifest.read_text()) if manifest.exists() else []
folder=root/'qwen_hotpot_2k/intervention_alignment'
for name in ('fig_intervention_alignment.png','fig_intervention_nc3_only.png',
             'intervention_alignment_per_layer.csv','intervention_alignment_per_pair.npz',
             'intervention_alignment_summary.json'):
    path=folder/name
    if path.exists():
        removed.append({'path':str(path),'bytes':path.stat().st_size,
                        'reason':'superseded by completed paired three-context experiment'})
        path.unlink()
manifest.write_text(json.dumps(removed,indent=2)+'\n')
PY
printf 'COMPLETE %s\nFigure: nc_out/fig_prior_suppression_intervention_2k.png\n' "$(date -Is)" | tee "$status_file"
