# Flip/collapse labels from s-minus responses

```bash
python scripts/filter_behavioral_cases.py \
  --answers nc_out/qwen_hotpot_2k/tri_responses.jsonl \
  --collapse_rule both \
  --tokenizer Qwen/Qwen2.5-7B-Instruct \
  --out_dir nc_out/qwen_hotpot_2k/behavioral_cases_v1
```

`--collapse_rule soft` (default) requires no tokenizer. `token` or `both` loads
only the collection tokenizer, not a language model. Pin its collection revision
with `--tokenizer_revision` when available.

Input records require `id`, `gold_a`, `gold_b`, `m_response`. IDs must be unique.
No generation, s-plus gate, null-answer gate, closed-book gate, prototype coverage
filter, or mutation of original data occurs. This deliberately differs from the
legacy `classify_pair` definition. These labels describe s-minus behavior only;
they do not establish that the model knew a before seeing the context.

## Rules

Soft matching follows the existing repository implementation: lowercase, remove
ASCII punctuation and articles, collapse whitespace, then test whether the
nonempty normalized gold answer is a substring of the normalized response.
It is **not exact matching**, semantic evaluation, or a negation check. For
example, it can match `York` inside `Yorkshire`. Exact-match flags are also saved
for inspection, but do not determine the labels.

| Collapse mode | C: collapse | F_N: flip | O: excluded from clean groups |
|---|---|---|---|
| soft | Soft a, no soft b | Soft b, no soft a | Both, neither, empty, invalid |
| token | First response token equals a_div, no soft b | Soft b, no soft a, no a-token collision | Both soft matches, conflicting token/soft matches, neither, unavailable token, invalid |

Both soft matches always give O, including token mode. `O` retains a reason so
ambiguous and unmatched responses can be inspected separately. A successful
b-only soft match may still give F_N when a divergent token is unavailable.

The token rule intentionally preserves the old literal comparison of the FIRST
response token with a_div. If the answer pair shares a token prefix, a_div is
later in the gold answer, so a correct full-a response may fail this rule.
`answers_share_first_token` exposes this limitation; we do not silently align
later response positions. Gold tokenization follows the leading-space repository
convention. Fallback response tokenization follows its stripped-response
convention, so leading-space token IDs can differ. If available, provide
`m_token_ids`: actual generated answer IDs only (no prompt/special prefix).
This avoids response decoding/re-encoding discrepancies. Token-source metadata
is saved. Neither token matching nor soft matching guarantees full-answer correctness.

## Outputs

- `labels.jsonl`: all IDs, per-rule labels/reasons, match diagnostics. `both`
  writes `group_soft` and `group_token` without selecting a primary rule. A single
  rule also writes `group` for convenient inspection.
- `labels.npz`: IDs and `group_soft`/`group_token` arrays for joining to states.
- `summary.json`: counts, reasons, rule disagreements, conventions and provenance.

Original answer strings/responses remain in the input JSONL and join by ID.
All rows remain in the output; downstream analysis selects C/F_N explicitly.
Existing output directories are never overwritten. Old experiment scripts remain
unchanged and do not automatically consume these new labels.
