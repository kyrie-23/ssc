# One-example causal pilot: context-dependent component interchange

## Question and limits

Does replacing a component's final-prompt output under s− with its output under
the SAME example's s0 reduce b preference, and does the reverse patch increase it?
Start with one clean flip as a discovery case. This is a causal effect of a
specific activation interchange; it is not yet a pure b-specific ablation, proof
of two streams, or population-level evidence. A negative result does not exclude
distributed, redundant, or earlier-position contributions.

The pilot changes no weights or prompts. It uses the exact input IDs and masks
in the completed collection's manifests and patches only the final prompt token
during prefill. Donor and recipient may have different lengths; each uses its
own final-prompt position, a functional-position alignment rather than a claim
that the whole token sequences align. Scope is batch-one Qwen/Llama/Mistral-style
models with decoder blocks exposing `mlp` and `self_attn`.

## Select one reviewable example first (CPU, no model loading)

```bash
python scripts/causal_patch_example.py \
  --run_dir nc_out/hotpot_2000_full_readout \
  --select_only \
  --out_dir nc_out/causal_example_selection_v1
```

Read `selection.json`. It includes the gold answers, full original responses,
exact prompts and token IDs, example ID, and source hashes. The selection rule:

- s− response exactly matches b after repository text normalization;
- s+ response exactly matches a and s− is an exclusive soft b match;
- actual first emitted a/b IDs differ (not a shared first generated prefix);
- s0 does not soft-match b;
- among qualifying examples, prefer s0 matching a, then source record order.

This is an up-front discovery selection, not representative sampling. s0
answering a does not prove a closed-book parametric prior. Before patching, the
tokenizer also checks that each actual first token decodes to a meaningful
prefix of its answer. A whitespace/formatting first token fails rather than being
treated as an answer contrast. Specify another `--example_id` if necessary.

## Scan one component type across blocks (GPU inference)

Use the selected ID below in place of EXAMPLE_ID:

```bash
python scripts/causal_patch_example.py \
  --run_dir nc_out/hotpot_2000_full_readout \
  --example_id EXAMPLE_ID \
  --component mlp --device cuda:0 \
  --out_dir nc_out/causal_example_mlp_v1
```

Alternatively omit `--example_id` to apply the same deterministic selection
directly. Default: all blocks, one at a time, with one random control per
interchange. `--layers 20 21 22 23 24 25 26 27 28` restricts the scan (1-based),
but an all-layer scan avoids assuming that only late blocks matter. Run
`--component attention` in a separate directory after inspecting the MLP result.
This patches the whole attention-module output, not individual heads.

Model name, dtype and (where recorded) commit are taken from the collection.
The script regenerates all three baseline responses and requires exact generated
token-ID reproduction before interventions. A mismatch stops the scan; do not
interpret a changed runtime/model as an intervention effect. Model/revision can
be overridden explicitly but baseline reproduction remains mandatory.

## Intervention and controls

For component output u at the final prompt position, the replacement is:

`u_recipient ← u_donor`.

This is an interchange, not subtraction of the class-mean vector and not a −D
logit-direction edit. All other token positions and components are unmodified.
Each condition patches one block only and resets hooks before the next trial.

| Recipient | Donor | Interpretation |
|---|---|---|
| s− | s0 | Remove a context-dependent contribution; candidate b-supporting effect |
| s0 | s− | Reverse transfer; test recovery/increase of b preference |
| s+ | s0 | Test disruption of correct-context answering |

For every recipient and block, an identity patch from its OWN baseline output
must leave the answer margin unchanged. For every interchange, a matched-norm
random edit controls perturbation magnitude: add an isotropic random direction
whose L2 norm matches `||u_donor − u_recipient_baseline||`. Seeds are fixed; use
`--random_repeats 5` for more draws after checking the initial case. A single draw
does not define a null distribution, and isotropic edits do not match activation
manifold structure. Norms after dtype rounding are reported.

Hooks fire only once, at the final prompt position in prefill. Cached decoding
continues normally. These interventions cannot remove information already stored
at other prompt positions or elsewhere in the cache; failure to flip an answer
is not proof that the component is irrelevant.

## Measurements

- Actual first-answer-token logits a and b, margin `logit_b − logit_a`, and
  probabilities of BOTH tokens over the full vocabulary.
- Complete greedy response and emitted token IDs under the intervention.
- Exclusive/ambiguous response membership can be inspected from soft_a/soft_b.
- Edit norm, block number, recipient/donor, and random seed index.

The token endpoints use the ACTUAL first IDs emitted in collected exact-a/s+
and exact-b/s− responses, not isolated leading-space gold encodings. They do not
measure full-answer conditional likelihood or independent latent a/b information.
Changes in probabilities/logits do not establish selective destruction of an
answer representation. No neural-collapse metric is estimated from one example.

Strong discovery evidence would be a bidirectional effect larger than matched
random controls, accompanied by the predicted decoded-answer change and limited
correct-context disruption. Even then, component interchange may move a mixture
of evidence, confidence and formatting-related information. Independent signal
measurements and held-out replication are needed before making a stream claim.

## Outputs and follow-up

- `selection.json`: immutable input/example review record.
- `baseline.json` and `baseline_component_outputs.npz`: original response and
  component activations at each context's readout position.
- `identity_checks.json`: same-context sanity checks.
- `trials.jsonl`: incrementally saved trial measurements and responses.
- `patch_effects.png`: layerwise margin changes for interchanges and random edits.
- `status.json`: RUNNING/FAILED/COMPLETE and run identity.

No overwrites, automated resume, multi-example run, or automatic “best layer”
selection. This is deliberately one discovery case. Inspect raw responses and
control results before fixing a protocol for additional examples. The old −D
code remains separate and is not run by this script.

Methodological reference: [Zhang and Nanda, Towards Best Practices of Activation
Patching in Language Models](https://arxiv.org/abs/2309.16042). Patching conclusions
depend on both intervention choice and endpoint; this pilot records them explicitly.
