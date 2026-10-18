# Empirical class means

`scripts/compute_empirical_means.py` averages cached hidden states across reference
examples, separately at each layer. It loads no language model and performs no
behavioral classification, plotting, or dataset reconstruction.

## Run

```bash
python scripts/compute_empirical_means.py \
  --states nc_out/qwen_hotpot_2k/hidden_states.npz \
  --answers nc_out/qwen_hotpot_2k/tri_responses.jsonl \
  --state s_minus \
  --tokenizer Qwen/Qwen2.5-7B-Instruct \
  --min_per_class 2 \
  --out_dir nc_out/qwen_hotpot_2k/empirical_means_v1
```

Use `--definition answer` to compute complete-answer means without loading a
tokenizer. For token means, use the tokenizer and revision from collection
(`--tokenizer_revision` accepts a pinned commit). This script reads local caches;
tokenizer loading can download tokenizer files, but never model weights.

`--state` is mandatory: this determines the reference condition, not the test
condition. Use a cache containing `H_s_plus`/`H_s_null` for those states (such as
`hidden_states_splus_s0.npz`). IDs are joined to JSONL records, never by row order.
Optional `ok_<state>` masks are respected. Nonfinite states, missing records,
empty/identical gold answers, and token-prefix failures are reported. Structural
errors and duplicate IDs fail explicitly. Where present, cached b-token labels
are checked against reconstructed labels.

## Definitions and interpretation

- **answer**: gold answer text, normalized only by NFC Unicode normalization and
  whitespace collapse. Case and punctuation remain distinct. No automatic alias
  merging, substring matching, or behavioral filtering is performed.
- **token**: gold a/b tokens at their first divergence, using the repository's
  leading-space tokenization convention. Strict-prefix or token-identical pairs
  have no valid divergent token and are excluded only from token means.

Both average final-prompt hidden states, not input embeddings, generated-token
states, or output-head rows. Position/layer conventions are inherited from the
cache; the final entry may already include final normalization.

Four files are produced: `answer_a.npz`, `answer_b.npz`, `token_a.npz`, and
`token_b.npz` (or only the requested definition). a/b pools are **separate**:
M[a] averages selected-context states labeled by gold_a; M[b] averages states
labeled by gold_b. Pool membership does not depend on generated answers.
In s_minus, a is the prior label and b is the evidence label. Thus these are
condition- and role-specific empirical references, not pure context-independent
answer embeddings. Selecting s_plus does not make both pools answer-supporting.
An independent answer-supporting reference bank would need separate collection;
do not interpret this compatibility mode as implementing that bank.

Use independently collected reference examples for evaluation where possible.
Existing caches have already lost classes removed during collection. This script
cannot recover those examples, and coverage is conditional on the supplied cache.

## Artifact schema and exclusion

Every pool contains:

| Field | Meaning |
|---|---|
| `class_labels` | Complete-answer strings, or token IDs stored as strings |
| `counts` | Reference examples per class |
| `sums`, `means` | Float64 arrays `[class, layer, hidden]` |
| `eligible` | Whether the full reference count reaches the threshold |
| `ids`, `class_index` | Input membership; index -1 means excluded |
| `global_sum`, `n_reference` | Sufficient statistics for optional reference centering |
| `min_per_class` | Configured threshold |

Raw means and counts remain available even below the eligibility threshold.
Means are neither centered nor normalized. No random split is inferred.
`metadata.json` records definitions, counts, exclusions, input/script hashes, and
tokenizer provenance. Outputs require a new directory to prevent overwrites.

For an independent query, an eligible mean is `sums[c] / counts[c]`. For a query
that belongs to the reference class, remove its **original baseline** state and
decrement the count before testing eligibility. Five remaining examples require
six original members. The exploratory default is now two remaining references
(three original members for a query in its reference class). `get_mean` implements this and returns `(None, count)` for
an ineligible target; never substitute a zero vector. Keep references fixed when
scoring intervened states. Optional leave-one-out centering must also exclude the
query from `global_sum`/`n_reference` when it was a valid reference member.

## Verification

```bash
python -m unittest discover -s tests -p 'test_empirical_means.py' -v
```
