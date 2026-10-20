# Repair token-target analysis without rerunning collection

The old token helper prepended a space to every gold answer. That convention can
select different tokens from those generated at the start of a chat answer.
New analyses use `answer_start_no_added_space_v2`: stripped answer text, no invented
space and no added special tokens. This is explicitly answer-start encoding, not
a universal convention for arbitrary raw-text prompt suffixes.

An audit checks that encoding the saved prompt plus each answer preserves the prompt
token prefix and produces the same answer tokens. It also compares old/new first
tokens against saved generated IDs where the decoded response exactly equals a gold
answer (outer whitespace ignored). Failures are reported, not hidden or used to
change gold identities. A prompt that cannot roundtrip through decode/encode remains
unverified, even if the isolated answer encoding looks plausible.

Set cache location explicitly on eniac before running any tokenizer/checkpoint tool:

```bash
export HF_HUB_CACHE=/jumbo/yaoqingyang/benjamin/hf_cache

python scripts/audit_answer_tokenization.py \
  --run_dir nc_out/hotpot_2000_full_readout \
  --out_dir nc_out/hotpot_2000_full_readout/tokenization_audit_v2

python scripts/find_recollapse_examples.py \
  --run_dir nc_out/hotpot_2000_full_readout \
  --model_name Qwen/Qwen2.5-7B-Instruct \
  --out_dir nc_out/hotpot_2000_full_readout/recollapse_answer_start_v2
```

Inspect the audit summary and candidate's `boundary_checks`, token checks and
`pilot_eligible`. Never interpret failure as an instruction to bypass verification.
The scanner checks both proposed gold continuations at the saved s-minus prompt
boundary. This does not prove the ungenerated b continuation is correct or that the
counterfactual document answers the question. Inspect the actual frozen prompt too.

Rebuild analysis artifacts only after reviewing the tokenization audit:

```bash
python scripts/compute_empirical_means.py \
  --states nc_out/hotpot_2000_full_readout/readouts/s_minus.npz \
  --answers nc_out/hotpot_2000_full_readout/responses.jsonl \
  --state s_minus --definition both --min_per_class 2 \
  --tokenizer Qwen/Qwen2.5-7B-Instruct \
  --tokenizer_revision a09a35458c702b33eeacc393d103063234e8bc28 \
  --out_dir nc_out/hotpot_2000_full_readout/means_answer_start_v2

python scripts/audit_cleaning.py \
  --answers nc_out/hotpot_2000_full_readout/responses.jsonl \
  --prompts nc_out/frozen_hotpot_2000_seed42/prompts.jsonl \
  --states nc_out/hotpot_2000_full_readout/readouts/s_minus.npz \
  --state s_minus --collapse_rule both \
  --tokenizer Qwen/Qwen2.5-7B-Instruct \
  --tokenizer_revision a09a35458c702b33eeacc393d103063234e8bc28 \
  --out_dir nc_out/hotpot_2000_full_readout/cleaning_answer_start_v2
```

Pass `--means_dir .../means_answer_start_v2` and, for behavioral plots,
`--audit .../cleaning_answer_start_v2/audited.jsonl` to the existing plotting commands.
Use new output directories. Token plotters reject unversioned/legacy means, and
`--rule token` rejects legacy behavioral labels. Old saved CSV plots can still be
viewed as historical artifacts but are not relabeled as v2.

Preserved: frozen prompts, generations, hidden states, soft behavioral labels,
full-answer class identities, original source files. Changed: token memberships,
token-rule behavioral labels, resulting token prototypes, NC plots and scanner
trajectories. Legacy cache Y labels are counted as discrepancies and never reused.
No prompt construction changes, new generation, or suppression occurs here.

The old collection/legacy experimental scripts are historical paths; the v2
cached-analysis tools above must be used for these repaired results.
