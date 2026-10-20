# Select a baseline recollapse before suppression

Run on the machine holding the completed collection and matching checkpoint:

```bash
python scripts/find_recollapse_examples.py \
  --run_dir nc_out/hotpot_2000_full_readout \
  --model_name Qwen/Qwen2.5-7B-Instruct \
  --out_dir nc_out/hotpot_2000_full_readout/recollapse_candidates_v1
```

Alternatively use `--model_dir` with the actual local checkpoint directory.
This is a CPU scan, not generation or full-model inference. It reads the s-minus
hidden cache, output-head rows and final RMSNorm weights. Hub mode may download
checkpoint shards for both weights. Memory is dominated by the cached states.
The collection model commit is used by default; `--revision` explicitly overrides
it. The user must supply the checkpoint matching the source collection.

Selection first requires exclusive soft matching to a under s-minus, and exclusive
soft matching to a under s-plus. It does not require any particular s-null answer.
Existing construction/review flags are not automatic exclusions: inspect the frozen
prompts for the selected ID before intervening. Soft matching is normalized substring
matching, not semantic or strict exact matching.

For each retained example, apply the checkpoint's final RMSNorm to each cached
block output except the last: HF already returned that last state normalized.
Omit the embedding state. Float32 calculations on stored states can differ slightly
from the original reduced-precision model. Supported architectures are Qwen2,
Llama and Mistral with separate output weights.

The primary readout is mean gold-answer-token logit(b) minus mean token logit(a),
using answer-start encoding with no added leading space. Repeated tokens retain their
multiplicity. This is a fixed-position readout, not autoregressive full-answer
likelihood. A recollapse has an intermediate positive peak exceeding
`--min_peak_margin` (default 0.5 logits) and a negative final margin. Use zero to
recover a strict positive-crossing criterion. The threshold is a screening choice,
not a statistical significance test. Larger peaks are not necessarily more robust
or representative examples.

The first-divergent-token margin is also recorded independently. Ranked candidates
prioritize cases that recollapse under BOTH readouts, have immediate divergence in
answer-start encoding, and whose a_div matches the actual first emitted
token under s-plus and s-minus. Both proposed answer tokenizations must also pass the saved prompt-boundary
roundtrip check. This conservative pilot filter can return zero even
when there are many descriptive recollapses. It verifies the proposed a/b tokenizations against the saved prompt boundary. A
collapse does not actually generate b, so this remains a tokenizer check rather
than an observed b response. See `tokenization_v2.md` for the migration audit.

Outputs:

- `summary.json`: counts, exclusions, source hashes, chosen ID and token conventions.
- `scanned.jsonl`: every baseline collapse scanned, including no-uptake cases.
- `candidates.jsonl`: recollapses ranked by pilot eligibility then mean-token peak.
- `selected.json`: first ranked candidate; check `pilot_eligible` before suppression.
- `candidate_trajectories.png`: top five trajectories (adjust `--top_k`).
- `trajectories.csv`: both readouts at every block output for every scanned example.

The proposed suppression blocks start AFTER the measured evidence peak, through the
last block. A peak at block k means edits at blocks k+1 through L. These are suggested
baseline-defined windows only: this script performs no interventions. If no
recollapses exist, it writes the summary and scan but no selection or plot.
Existing output directories are rejected; choose a new directory for each scan.

Do not pass this collapse to `causal_patch_example.py`: that earlier script selects
flips for component interchange and intentionally rejects collapse examples.
