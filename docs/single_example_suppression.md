# One recollapse: suppression of negative-D block updates

Use `scripts/suppress_recollapse_example.py` after v2 candidate selection and manual
question/evidence review. This is GPU inference; it does not rebuild any prompts.
The Muhammad Ali 1942/2009 example is accepted as an initial demonstration only:
the retained 2016 death date makes the counterfactual implausible.

The selection can be a single JSON object, or the scanner's `candidates.jsonl`
with `--example_id`. The direct command requires no additional export:

```bash
export HF_HUB_CACHE=/jumbo/yaoqingyang/benjamin/hf_cache
python scripts/suppress_recollapse_example.py \
  --run_dir nc_out/hotpot_2000_full_readout \
  --selection nc_out/hotpot_2000_full_readout/recollapse_answer_start_v2/candidates.jsonl \
  --example_id 5ac2a277554299657fa28ff3 \
  --device cuda:0 \
  --out_dir nc_out/suppression_year_v1
```

Alternatively export the chosen candidate into one JSON object:

```bash
export HF_HUB_CACHE=/jumbo/yaoqingyang/benjamin/hf_cache
python - <<'PY'
import json
from pathlib import Path
root=Path('nc_out/hotpot_2000_full_readout/recollapse_answer_start_v2')
for line in (root/'candidates.jsonl').open():
    r=json.loads(line)
    if r['id']=='5ac2a277554299657fa28ff3':
        with (root/'year_selection.json').open('x') as f: json.dump(r,f,indent=2)
        break
else: raise SystemExit('Candidate not found')
PY

python scripts/suppress_recollapse_example.py \
  --run_dir nc_out/hotpot_2000_full_readout \
  --selection nc_out/hotpot_2000_full_readout/recollapse_answer_start_v2/year_selection.json \
  --device cuda:0 \
  --out_dir nc_out/suppression_year_v1
```

Default strengths are 1 (remove negative-D component) and 2 (reverse it). The
window comes from the BASELINE mean-answer-token peak, starts with the following
block, and ends at the last block. For this year example that is 15 through 28;
the divergent-token peak is different and does not silently change the window.
Here D contrasts the output rows for the first digits 2 and 1, not entire years.
Mean digit-token logits are not full-answer likelihoods or evidence of a specific
year being fully represented. Inspect the complete generated response.

At each targeted block, project its output-minus-input update at the final prompt
position onto unit D; if negative, subtract lambda times that component. Subsequent
layers consume the edited state. Positive projections are untouched. Edits occur
once during prefill per selected block, not at later generated positions.

The script requires source baseline generation to reproduce exactly. A second
zero-strength run must reproduce its hidden states and generated IDs exactly.
Otherwise it fails before suppression. It independently verifies the v2 answer
tokens and saved prompt boundary. The model revision and dtype come from collection.

Controls at the first requested strength: equal-count early block window and
three seeded random orthogonal directions in the actual window. Random-direction
updates are conditionally suppressed too; their edit norms are not matched to D.
Edit projections and requested/actual magnitudes are logged. If an early control
window overlaps the real window, it is not a disjoint localization control; report
the actual windows. Single-example random controls do not establish significance.

Outputs are `results.jsonl` (incremental generated responses, token metrics,
first-token ranks, soft matches, edit events), `states.npz` (each condition, all
layer indices including embedding and normalized final state), `geometry.csv`,
`geometry.png`, and `status.json`. Output directories are never overwritten.

Geometry: raw per-example cosine to a/b output-head rows, mean/divergent token
logit trajectories with final normalization, and signed parallel plus perpendicular
change from baseline. These cosines are NOT class NC3; one example cannot yield
class-based NC1 either. The final state's change mixes the last block with final
normalization. Perpendicular change can arise from normalization as well as later
nonlinear computation; it is not proof of a competing knowledge stream.

Optional `--means_dir nc_out/hotpot_2000_full_readout/means_answer_start_v2` adds
cosine to fixed layerwise gold-a/b token prototypes, centered on the gold-a
reference pool excluding the query. The original CACHE state is removed for LOO,
not the rerun or intervened state. Missing/undersized classes are reported via
counts and omitted, not converted to zero. Prototypes use the stored min count.
Both full-space and D-perpendicular empirical alignment are saved. Because the
projected output-head vectors become identical after projecting out D, there is
no corresponding a/b output-head contrast in that subspace.

Keep this a one-example pilot. Aggregate class NC1/NC3 require a multi-example
intervention cache with fixed cohorts and classes, and are a subsequent step.
