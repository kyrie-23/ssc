# GPU-machine commands

Run from a checkout of the benjamin branch, with the desired Python environment
active. The machine needs PyTorch with CUDA and enough space for model weights
plus a few GiB of readout caches. No all-token archives are written by default.

## Update and install

```bash
git switch benjamin
git pull --ff-only origin benjamin
python -m pip install -r requirements.txt
```

For a fresh checkout instead:

```bash
git clone --branch benjamin --single-branch https://github.com/kyrie-23/ssc.git ssc-benjamin
cd ssc-benjamin
python -m pip install -r requirements.txt
```

## Pilot: 25 pairs from the frozen 2,000-pair construction

```bash
DS=hotpot N=2000 SEED=42 DEVICE=cuda:0 bash sh/run_clean_collection.sh pilot
```

This exports the existing construction unchanged (same raw loading and seed,
no new validation gate), generates all three contexts, separately extracts final
prompt states from identical tokenized inputs, combines readouts, audits both
matching rules, and builds both prototype definitions from the unfiltered cache.
The pilot is the first 25 records of that SAME frozen 2,000-pair construction.
It is a technical check; many classes may fail the minimum count at this size.

Inspect:

```bash
python -m json.tool nc_out/hotpot_2000_pilot_readout/cleaning/summary.json
python -m json.tool nc_out/hotpot_2000_pilot_readout/means_sminus/metadata.json
du -sh nc_out/hotpot_2000_pilot_readout
```

Check raw/selected group counts, technical failures, review flags, and prototype
coverage. Construction warnings are flags, not default exclusions. s+/s0 gates
and class-count filters do not select the behavioral cohort.

## Full run using the same frozen prompts

```bash
DS=hotpot N=2000 SEED=42 DEVICE=cuda:0 bash sh/run_clean_collection.sh full
```

Outputs are under `nc_out/hotpot_2000_full_readout/`: full raw `responses.jsonl`,
context-specific `readouts/*.npz`, `cleaning/summary.json`, `cleaning/review.jsonl`,
`cleaning/selected_soft.jsonl`, `cleaning/selected_token.jsonl`, and
`means_sminus/{answer_a,answer_b,token_a,token_b}.npz`.

The means retain separate a/b label pools from s-minus, as documented in the
empirical-means guide. They are not an independent answer-supporting reference
bank. Selected behavioral cohorts are deliberately NOT used to fit the means.

Run inside tmux for long jobs. Outputs are never overwritten and there is no
automatic resume yet. An overlength prompt or GPU failure stops the run and
records status; inspect it before choosing a new output directory. To rerun
without replacing artifacts, set e.g. `RUN=nc_out/hotpot_2000_pilot_readout_v2`.
The full run reprocesses the pilot subset. Prompt and dataset content, model
revision, runtime, and hardware can affect historical reproduction; pin cached
dataset/model revisions for comparisons to old runs. Model/tokenizer revision
pinning is supported by the individual capture commands; the wrapper uses their
default revision. No guarantee of matching old response labels is implied.

Set `PY=/path/to/python` to choose an interpreter or `MODEL=...` to change model.
Keep MODEL unchanged between pilot and full for the intended comparison. The
wrapper defaults to bfloat16; use the individual capture command for other dtypes.

## Tests

```bash
python -m unittest discover -s tests -v
```
