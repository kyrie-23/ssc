# Generate answers and extract final-prompt states

`scripts/capture_generation_states.py` is the integrated replacement collection
path. Its default `--capture_mode readout` uses two inference passes: generate
without retaining hidden states, then reuse the exact input IDs and attention
mask for one prompt forward. Only the final prompt position is written to disk,
separately at each returned state index. No prompt reformatting or retokenization
occurs between these passes. Legacy `capture_states.py` and `gen_responses.py` remain unchanged for old
runs; they do not automatically use this new path.

## Frozen input

Supply JSONL with one record per example, each containing `id`, `gold_a`,
`gold_b`, and context objects with exact prompt text:

```json
{"id":"example-1","gold_a":"Paris","gold_b":"Rome","s_plus":{"prompt":"..."},"s_minus":{"prompt":"..."},"s_null":{"prompt":"..."}}
```

No triplets are reconstructed, no fallback construction is invoked, and no
behavioral/class-size filtering occurs. Construct and review this manifest
before launching collection. Input IDs must be unique.

```bash
python scripts/capture_generation_states.py \
  --prompts frozen_triplets.jsonl \
  --model_name Qwen/Qwen2.5-7B-Instruct \
  --device cuda:0 --torch_dtype bfloat16 \
  --max_input_tokens 4096 --max_new_tokens 32 --capture_mode readout \
  --out_dir nc_out/integrated_capture_v1
```

Use `--revision` to pin the model/tokenizer. Chat formatting is applied once,
with no second addition of special tokens. `--format raw` is an explicit opt-in
for models/tasks without a chat template. Overlength inputs are rejected rather
than silently truncated, including a check against the model context budget.
Generation is batch-one, greedy, with one beam and KV caching.

## Saved values

Each `example_NNNNNN/<context>/` contains:

- `manifest.json`: exact original and formatted prompts, input token IDs and
  attention mask, complete decoded response, actual generated token IDs, extraction
  indexing, source dtypes, and RUNNING/FAILED/COMPLETE status.
- `forward_NNNNN.npz` (**all_tokens mode only**): one file per actual generation forward. `input_ids` gives
  the computed tokens and `sequence_positions` their indices in the full sequence.
  Each `layer_NNN` has shape `[1, computed token positions, hidden dimension]`.
- `prompt_readout.npz`: `[1, state index, hidden dimension]` under `H_s_minus`,
  `H_s_plus`, or `H_s_null`, plus the example ID. This provides the final prompt
  token needed by empirical-mean analysis. This is the only state file in the
  default mode. Generation output is checkpointed before the extraction forward.

State zero is the model's returned embedding-stage representation; later entries
are the model's returned intermediate states. The final entry may include final
normalization rather than a separate raw final-block output. These are hidden
representations, not just static embedding lookup weights.

In the default mode, extraction processes the entire exact prompt, including
chat control tokens, but saves only its final position. All-token and generated-
token hidden states are not stored. The extraction pass can still temporarily
materialize hidden states on the GPU; disk savings do not eliminate that peak.

The following details apply only to the explicit `--capture_mode all_tokens`
diagnostic option retained from the earlier implementation:

The initial forward processes every prompt token, including chat control tokens.
Cached decoding then processes one newly fed token each forward; previous token
states are not recomputed or duplicated. The last emitted token (often EOS) is
not normally fed back into the model, so it has a saved ID but no hidden state.
The manifest documents this distinction. No extra synthetic forward is added.

In all_tokens mode, files are streamed to CPU/disk after each forward. Storage defaults to float32
to preserve float16/bfloat16 model outputs; `--storage_dtype float16` explicitly
allows a lossy alternative. At float32, 4,096 prompt tokens × 33 state entries ×
4,096 dimensions require about **2.1 GiB per context before compression**.
All prompt states are still materialized by the model for that forward, so GPU
peak memory increases too. Start with a small pilot.

Default readout storage scales with examples × contexts × state indices × hidden
size, not prompt length. For Qwen2.5-7B's 29 returned states and hidden size 3,584,
2,000 examples × 3 contexts require about 2.3 GiB of float32 state values before
compression, plus response/input metadata and archive overhead. Prompt length
still affects runtime and peak GPU memory.

The run-level `responses.jsonl` preserves full responses and answer token IDs,
and can be passed to `filter_behavioral_cases.py`. A record is appended only
after all requested contexts finish. Completed context manifests remain available
if a later context fails. `run.json` records provenance and overall status.
There is no automatic resume/aggregation yet: use a fresh output directory, and
join per-example readout caches by ID in subsequent collection infrastructure.

## Validation

Tests instantiate a small random Qwen2 model locally (no model downloads). They
check that default generation and extraction receive identical IDs/masks, save
no all-token archives, and reproduce direct final-position states. The optional
all-token mode tests check identical generated tokens with/without capture, every saved layer/token
against direct prefix forwards, prompt-readout extraction, length rejection,
overwrite protection, and hook cleanup/status recording on storage failure.
This does not replace a pilot on the actual research model/GPU.
