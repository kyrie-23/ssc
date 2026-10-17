# Cleaning existing data without changing prompt construction

`scripts/audit_cleaning.py` inspects existing responses. It never generates,
reconstructs, rewrites, or repairs s+/s-/s0 prompts. Construction validation and
fallback method are annotations read from an optional frozen prompt file.

```bash
python scripts/audit_cleaning.py \
  --answers nc_out/qwen_hotpot_2k/tri_responses.jsonl \
  --collapse_rule both --tokenizer Qwen/Qwen2.5-7B-Instruct \
  --out_dir nc_out/qwen_hotpot_2k/cleaning_audit_v1
```

Use `--collapse_rule soft` (default) without a tokenizer. Optional `--prompts`
accepts original frozen triplets with gold identities, construction_method, and
validation metadata. Optional `--states` accepts an existing NPZ state cache;
`--state` selects its context (default s_minus). State checks do not regenerate
any model inputs. Duplicate IDs fail explicitly, not by silently deduplicating.

## Separate decisions

1. **Technical validity**: required fields, distinguishable nonempty gold answers,
   nonempty s-minus response; when supplied, state availability, capture mask,
   finite state values, prompt-record availability, and identical gold identities.
2. **Behavior**: unchanged labels from `filter_behavioral_cases.py`, computed
   independently of state validity. Soft a/b exclusive matches and token-collapse
   rules retain their previous definitions. O includes both/neither/invalid.
3. **Optional eligibility**: only explicitly requested switches impose further
   exclusions. `--require_validation_pass` requires recorded construction checks
   to pass (unknown fails); `--require_splus_a` requires a soft a match under s+.
   No null-answer or class-frequency gate is applied.
4. **Review flags**: substring-only matches, matches inside a larger word,
   multiline responses, changed match results after legacy first-line cutting,
   possible negated answer mentions, failed construction validation, and B_swap.
   Flags are diagnostics, not automatic semantic judgments or default exclusions.
   `--exclude_review_flags` explicitly produces a stricter sensitivity cohort.

Missing optional metadata is unknown, not a failure. If you explicitly supply a
state/prompt source, missing IDs or answer mismatches are technical failures.
No token-class-size requirements are imposed. Construction failures and chain
swaps remain eligible by default to preserve the original construction population;
they are flagged so sensitivity cohorts can be compared without rebuilding data.

The source soft matcher is deliberately preserved, including substring hits such
as York in Yorkshire and inability to understand negation. Review flags expose
these limitations without silently changing the experiment definition. Full
responses are never cut to their first line. Old caches that already contain
only the first line cannot recover discarded response text.

## Outputs

- `audited.jsonl`: every original record and unmodified field, with nested
  `cleaning` annotations, per-rule labels, eligibility, and exclusion reasons.
- `selected_soft.jsonl` / `selected_token.jsonl`: eligible C/F_N records, one
  independently selected cohort per requested rule.
- `review.jsonl`: flagged, technically invalid, or behaviorally excluded records.
  Inclusion in review does not imply exclusion from selected cohorts.
- `summary.json`: a sequential attrition funnel, group counts, counts for all
  reasons, mutually exclusive first-exclusion counts, rule disagreements, legacy
  gate comparisons, configuration, and source hashes. Counts of all reasons can
  overlap; first-exclusion counts plus selected count equal the input denominator.

Legacy-gate comparison applies the old s+-a and flip-only null-neither conditions
to the NEW labels. It does not reproduce the legacy classifier's priority for
ambiguous responses; it is a gate diagnostic, not a full historical replication.

Input response IDs define the denominator. Samples removed before those records
were written cannot be counted or recovered here. Missing generation stop flags,
truncation information, and provenance in old runs are not inferred from text.

Do not automatically use selected flip/collapse records to FIT class means:
that would make reference construction depend on the behavior under study. Keep
reference eligibility and evaluation-cohort eligibility separate.

## Verification

`python -m unittest discover -s tests -v` covers preservation of raw inputs,
optional gates, substring pitfalls, ambiguous outputs, missing metadata, state
validity, and attrition-count reconciliation. A real-data audit remains necessary
once the research-machine caches are available.
