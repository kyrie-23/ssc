"""
ekc_trajectory_intervention.py — May-2026 spec, Step 3 (GPU).

Trajectory-guided causal intervention on the ``C_recollapse`` subset
identified by ``ekc_trajectory_analysis.py``.

§5.1 update — late recollapse band as the primary surgical window
-----------------------------------------------------------------
The Apr-2026 spec proposed a 3-layer window around the recollapse
crossing ``τ_i^↓``:

    W_i^{τ↓} = { τ_i^↓ − 1, τ_i^↓, τ_i^↓ + 1 }      (kept as control)

Empirically (May-2026 9-cell sweep) we found that the *off-late* control
— layers ``[L − 3, L − 1]`` — produced 30–40× larger ΔM than the
crossing window. We therefore reframe the causal target as the
**post-recollapse late band**:

    W_i^{late} = { ℓ : ℓ ≥ τ_i^↓  AND  ℓ / L ≥ 0.75 }

Theoretical reading: once K retakes dominance at τ_i^↓, the remaining
late layers are an answer-selection phase that repeatedly amplifies the
parametric prior. The causal target is this entire post-recollapse band,
not the crossing instant.

§5.2 update — two-tier endpoint
-------------------------------
Hard rescue (greedy ŷ_int ≈ b) is OOD-noisy and sparse. We now report
both:

  Soft causal endpoint (per-pair):
      ΔM_i  = M_b−a^post − M_b−a^baseline    (toward-b margin shift)
      M_b−a^post > 0                         (post-intervention sign flip)
  Hard behavioral endpoint:
      ŷ_int(s^-) ≈ b                         (greedy-decode rescue)

Soft criteria (S1–S4) and hard criteria (I1–I6) are reported side by side.

§5.3 update — s+-preserving "excess" intervention (optional)
-------------------------------------------------------------
With ``--also_excess_intervention`` we add a second condition,
``real_excess``, that suppresses only the *excess* toward-a residual
update relative to the redacted-support baseline ``s^0``:

    Δh' = Δh^C − λ · min(0, ⟨Δh^C − Δh^0, d⟩) · d / ||d||²

Operationally this requires one extra forward through ``s^0`` with
capture-only hooks to recover ``⟨Δh^0_l, d⟩`` per layer at the readout
position; that scalar is then subtracted from C's per-layer scalar
before the suppression decision.

§5.4 — primary subject is C_recollapse only
-------------------------------------------
The script always reports the full C_recollapse subset; C_no_uptake and
C_other are intentionally excluded from the main causal claim because
they have no τ_i^↓ to anchor a window.

§5.5 — O group control
----------------------
When the Stage-A trajectory npz contains ``group == 'O'`` rows (requires
the EKC main script to have been run with ``--require_groups F_N,C,O``),
``--no_o_group=False`` runs the same intervention on a matched O-pair
sample using the median ``τ_i^↓`` from C_recollapse. Otherwise the O
control is skipped and the missing-O attrition is flagged in the JSON
summary.

For each pair i ∈ C_recollapse the script defines its window per
``--window_mode`` (default: ``late_recollapse_band``) and at every
ℓ ∈ W_i edits the residual update at the *readout token position*
(P − 1) — the position whose next-token logits decide the answer.

──────────────────────────────────────────────────────────────────────
Intervention A (primary, §3.4) — late knowledge-restoring suppression
──────────────────────────────────────────────────────────────────────
Define the answer direction in the unembedding row space:

    d_i = (W_U[b_div] − W_U[a_div]) / ||W_U[b_div] − W_U[a_div]||

where (a_div, b_div) are the first divergent answer-token ids of (gold_a,
gold_b). Per-layer residual update at the readout token is

    Δh_{i,ℓ} = h_{i,ℓ+1} − h_{i,ℓ}

If ⟨Δh, d⟩ < 0 (the layer is pushing the residual TOWARD a, i.e. it is
*restoring* the parametric prior), the hook removes that component:

    Δh' = Δh − λ · min(0, ⟨Δh, d⟩) · d / ||d||²        (λ = 1 by default)

Equivalently, the layer's *output* at the readout position is corrected by
``− λ · min(0, ⟨Δh, d⟩) · d / ||d||²``. All other positions and all other
layers are left untouched, so this is a surgical, sign-aware edit.

Endpoint: (i) ΔM_i := M_b−a^post − M_b−a^baseline at the readout position,
where M_b−a is the post-norm logit margin computed by the model's own LM
head; (ii) RescueRate := Pr[ŷ_intervened ≈ b | i ∈ C_recollapse], measured
by greedy decoding ``--gen_max_tokens`` tokens through the same hook.

──────────────────────────────────────────────────────────────────────
Controls (§3.6)
──────────────────────────────────────────────────────────────────────
1. **off_window_random**:  same window size at random non-W_i layers.
2. **off_window_early**:   layers {1, 2, 3}.
3. **off_window_late**:    last three layers.
4. **off_window_tau_up**:  three layers around τ_i^↑ instead of τ_i^↓.
5. **wrong_direction**:    same window, project onto a *random* unit vector
                           orthogonal to d (read scalar, suppress that
                           component) — should NOT rescue.
6. **noop**:               same window, λ = 0 (sanity).
7. **s_plus_preservation**: apply the real intervention to the s+ prompt;
                            should not flip ŷ(s+) away from a.
8. **O_group**:            apply real intervention to a matched
                           |C_recollapse|-sized sample of O pairs (using a
                           median τ_i^↓); should not exhibit a coherent
                           rescue pattern.

Intervention B (auxiliary): residual-stream patching from a (random) F_N
donor at the readout position over W_i, with paired wrong-donor / null-donor
controls. Off by default; enable with ``--also_intervention_b``.

──────────────────────────────────────────────────────────────────────
Inputs (cached on disk)
──────────────────────────────────────────────────────────────────────
* ``outputs/ekc_matrix/<cell>/ekc_per_pair.npz``                 (signals)
* ``outputs/ekc_trajectory/<cell>/ekc_trajectory_per_pair.npz``  (τ↑, τ↓,
  sub_group)
* ``outputs/tri_support_matrix/<cell>/tri_support_per_pair.jsonl`` (cached
  ŷ(x±/0), gold_b, used to rebuild prompts via the same explicit-gold_b
  reconstruction as ``evidence_knowledge_competition.py``)

Outputs (per cell, in ``--out_dir``)
------------------------------------
* ``ekc_intervention_per_pair.npz``     — every condition's ΔM, M_post,
                                          flip flag, etc., per pair
* ``ekc_intervention_summary.json``     — RescueRate + bootstrap CI per
                                          condition, criteria pass/fail
* ``fig_ekc_intervention_rescue.png``   — bar chart of RescueRate +
                                          ΔM (mean ± CI)
* ``fig_ekc_intervention_margin_dist.png`` — ΔM distribution, real vs
                                          controls

Usage
-----
Per cell (typically launched by ``sh/run_ekc_trajectory.sh``)::

    python ekc_trajectory_intervention.py \\
        --model_name Qwen/Qwen2.5-7B-Instruct \\
        --model_short qwen \\
        --dataset hotpot \\
        --out_dir outputs/ekc_trajectory_intervention/qwen_hotpot
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False

from multihop_data_loader import load_samples
from layer_tri_support import _auto_max_length
from hotpot_support_experiment import soft_match, _generate_answer

from evidence_knowledge_competition import (
    rebuild_triplet_with_explicit_gold_b,
    classify_pair,
    load_responses_from_jsonl,
)
from ekc_circuit_utils import (
    find_decoder_layers,
    find_final_norm,
    find_lm_head,
    candidate_first_div_token_ids,
    tokenize_with_truncation,
)


# ─────────────────────────────────────────────────────────────────────────────
#  Hook context manager — Intervention A
# ─────────────────────────────────────────────────────────────────────────────

class TrajectoryHookContext:
    """Per-layer residual-update intervention at one token position.

    Three modes:

      * ``"suppress_negative"`` — subtract only the negative-along-d component
        of Δh (knowledge-restoring) inside the window. This is Intervention
        A as defined in §3.4.
      * ``"suppress_all"``      — subtract the full ⟨Δh, d⟩ component
        (more aggressive; used as a sanity sweep with ``--lambda_full``).
      * ``"noop"``              — capture ⟨Δh, d⟩ but make no edit.

    Recording: ``self.deltas[ℓ]`` = ⟨Δh_{ℓ}, d⟩ at the target position for
    every layer (including ones outside the window — read but not edited).
    """

    def __init__(
        self,
        model,
        target_pos: int,
        target_layers: Sequence[int],
        d_dir: torch.Tensor,
        mode: str = "suppress_negative",
        lam: float = 1.0,
        baseline_deltas: Optional[np.ndarray] = None,
    ):
        """If ``baseline_deltas`` is provided (1-D, length n_layers, fp32),
        the suppression rule operates on the *excess* scalar
        ``s_eff = ⟨Δh, d⟩ − baseline_deltas[ℓ]``  (§5.3 excess intervention):

            Δh' = Δh − λ · min(0, s_eff) · d / ||d||²

        ``baseline_deltas`` is typically obtained from a prior capture-only
        forward through ``s^0`` (or any other baseline prompt).
        """
        self.model = model
        self.layers = find_decoder_layers(model)
        self.n_layers = len(self.layers)
        self.target_pos = int(target_pos)
        self.target_layers = set(int(l) for l in target_layers)
        self.mode = mode
        self.lam = float(lam)
        # d_dir lives in residual space; cast to fp32 for stable hooks.
        self.d_dir = d_dir.to(torch.float32).detach()
        self.d_norm_sq = float((self.d_dir * self.d_dir).sum().clamp_min(1e-12))
        self.baseline_deltas = (
            None if baseline_deltas is None
            else np.asarray(baseline_deltas, dtype=np.float32).copy()
        )
        self._handles: List[Any] = []
        self.deltas = np.full(self.n_layers, np.nan, dtype=np.float32)
        self.applied = np.zeros(self.n_layers, dtype=np.int32)

    def __enter__(self):
        for ell, layer in enumerate(self.layers):
            self._handles.append(
                layer.register_forward_hook(self._make_hook(ell))
            )
        return self

    def __exit__(self, *exc):
        for h in self._handles:
            try: h.remove()
            except Exception: pass
        self._handles = []

    def _make_hook(self, layer_idx: int):
        target_pos = self.target_pos
        d_dir = self.d_dir
        d_norm_sq = self.d_norm_sq
        lam = self.lam
        mode = self.mode
        in_window = (layer_idx in self.target_layers) and (mode != "noop")

        def hook(_module, inputs, output):
            # input: hidden_states tensor (B, T, d). output: same shape OR
            # tuple whose [0] is the hidden state (HF convention varies).
            if isinstance(inputs, tuple):
                h_in = inputs[0]
            else:
                h_in = inputs
            if isinstance(output, tuple):
                h_out = output[0]
                tail = output[1:]
            else:
                h_out = output
                tail = None
            if h_out.dim() < 3 or h_out.shape[1] <= target_pos:
                return None
            # Δh at the readout position
            delta = (h_out[0, target_pos, :].detach().to(torch.float32)
                     - h_in[0, target_pos, :].detach().to(torch.float32))
            scalar = float((delta * d_dir.to(delta.device)).sum().item())
            self.deltas[layer_idx] = scalar
            if not in_window:
                return None
            # §5.3 excess: subtract baseline scalar (e.g. ⟨Δh^0, d⟩) from
            # the C-run scalar before the suppression decision; then the
            # correction amount is also based on the excess.
            if self.baseline_deltas is not None:
                s_eff = scalar - float(self.baseline_deltas[layer_idx])
            else:
                s_eff = scalar
            # decide correction sign
            if mode == "suppress_negative" and s_eff >= 0:
                return None
            sub_amount = lam * s_eff / d_norm_sq        # scalar
            correction = sub_amount * d_dir.to(h_out.device, dtype=h_out.dtype)
            new_h_out = h_out.clone()
            new_h_out[0, target_pos, :] = (
                new_h_out[0, target_pos, :] - correction
            )
            self.applied[layer_idx] = 1
            if tail is not None:
                return (new_h_out,) + tail
            return new_h_out
        return hook


# ─────────────────────────────────────────────────────────────────────────────
#  Hook context manager — Intervention B (residual-stream patching)
# ─────────────────────────────────────────────────────────────────────────────

class ResidualPatchHookContext:
    """Replace the residual stream at the readout token position over a set of
    layers with values copied from a *donor* run. Used by Intervention B.

    The donor's per-layer h_l at (its) target_pos is provided as
    ``donor_states[ell]`` (a 1-D fp32 tensor) for each ell in target_layers.
    """

    def __init__(
        self,
        model,
        target_pos: int,
        target_layers: Sequence[int],
        donor_states: Dict[int, torch.Tensor],
    ):
        self.model = model
        self.layers = find_decoder_layers(model)
        self.target_pos = int(target_pos)
        self.target_layers = set(int(l) for l in target_layers)
        self.donor_states = {int(l): v.detach() for l, v in donor_states.items()}
        self._handles: List[Any] = []

    def __enter__(self):
        for ell, layer in enumerate(self.layers):
            self._handles.append(
                layer.register_forward_hook(self._make_hook(ell))
            )
        return self

    def __exit__(self, *exc):
        for h in self._handles:
            try: h.remove()
            except Exception: pass
        self._handles = []

    def _make_hook(self, layer_idx: int):
        target_pos = self.target_pos
        if layer_idx not in self.target_layers or layer_idx not in self.donor_states:
            return lambda *a, **kw: None
        donor = self.donor_states[layer_idx]

        def hook(_module, _inputs, output):
            if isinstance(output, tuple):
                h_out = output[0]; tail = output[1:]
            else:
                h_out = output;    tail = None
            if h_out.dim() < 3 or h_out.shape[1] <= target_pos:
                return None
            new_h_out = h_out.clone()
            new_h_out[0, target_pos, :] = donor.to(
                new_h_out.device, dtype=new_h_out.dtype
            )
            if tail is not None:
                return (new_h_out,) + tail
            return new_h_out
        return hook


# ─────────────────────────────────────────────────────────────────────────────
#  Direction + measurement
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def get_d_direction(
    tokenizer, model, gold_a: str, gold_b: str,
) -> Optional[Tuple[torch.Tensor, int, int]]:
    """Return (d_dir, a_div, b_div). d_dir is a unit residual-space vector
    given by the unembedding row difference at the first divergent token."""
    a_div, b_div, _ = candidate_first_div_token_ids(tokenizer, gold_a, gold_b)
    if a_div < 0 or b_div < 0 or a_div == b_div:
        return None
    W_U = find_lm_head(model).weight              # (V, d) — same memory as embedding tied
    v = W_U[b_div].detach().to(torch.float32) - W_U[a_div].detach().to(torch.float32)
    nrm = torch.linalg.norm(v).clamp_min(1e-12)
    return v / nrm, int(a_div), int(b_div)


@torch.no_grad()
def measure_post_margin(
    model, tokenizer, prompt: str, max_length: int, device: str,
    a_div: int, b_div: int,
    hook_ctx,                    # opened context manager (or None for baseline)
) -> Tuple[float, int, int, str]:
    """One forward (with hook) → return (logit_b - logit_a) at the readout
    position, plus argmax id at that position, prompt_len.
    """
    full_t, P = tokenize_with_truncation(tokenizer, prompt, max_length, device)
    if hook_ctx is not None:
        with hook_ctx:
            out = model(input_ids=full_t, use_cache=False)
    else:
        out = model(input_ids=full_t, use_cache=False)
    # logits: (1, T, V). Readout pos predicts the next token, so use position P-1.
    logits = out.logits[0, P - 1, :].detach().to(torch.float32)
    margin = float(logits[b_div].item() - logits[a_div].item())
    argmax_id = int(logits.argmax().item())
    return margin, argmax_id, P, str(out.logits.dtype)


@torch.no_grad()
def greedy_with_hook(
    model, tokenizer, prompt: str, max_length: int, device: str,
    hook_ctx, max_new_tokens: int,
) -> str:
    """Greedy decode through an active hook. Hook fires only at the prefill
    step (target_pos lives there); subsequent steps see shape (1,1,d) so the
    in-hook ``output.shape[1] <= target_pos`` check returns None."""
    full_t, P = tokenize_with_truncation(tokenizer, prompt, max_length, device)
    eos_id = tokenizer.eos_token_id
    out_ids: List[int] = []
    cur = full_t
    if hook_ctx is None:
        ctx = _NullCtx()
    else:
        ctx = hook_ctx
    with ctx:
        out = model(input_ids=cur, use_cache=True)
        past = getattr(out, "past_key_values", None)
        next_id = int(out.logits[0, -1, :].argmax().item())
        out_ids.append(next_id)
        for _ in range(max_new_tokens - 1):
            if eos_id is not None and next_id == eos_id:
                break
            step = torch.tensor([[next_id]], device=device, dtype=torch.long)
            out = model(input_ids=step, past_key_values=past, use_cache=True)
            past = getattr(out, "past_key_values", None)
            next_id = int(out.logits[0, -1, :].argmax().item())
            out_ids.append(next_id)
    return tokenizer.decode(out_ids, skip_special_tokens=True).strip()


class _NullCtx:
    def __enter__(self): return self
    def __exit__(self, *exc): pass


# ─────────────────────────────────────────────────────────────────────────────
#  Window construction
# ─────────────────────────────────────────────────────────────────────────────

def make_window(center: int, n_layers: int, half_width: int = 1) -> List[int]:
    if center < 0:
        return []
    lo = max(0, center - half_width)
    hi = min(n_layers - 1, center + half_width)
    return list(range(lo, hi + 1))


def make_random_window(n_layers: int, size: int, exclude: Sequence[int],
                       seed: int) -> List[int]:
    rng = random.Random(seed)
    pool = [l for l in range(n_layers) if l not in set(exclude)]
    if len(pool) < size:
        return list(rng.sample(pool, len(pool))) if pool else []
    return sorted(rng.sample(pool, size))


def random_unit_vector_orthogonal(d_dir: torch.Tensor, seed: int,
                                  ) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    v = torch.randn(d_dir.shape[0], generator=g, dtype=torch.float32)
    # project out the d-component, normalise
    v = v.to(d_dir.device)
    v = v - (v * d_dir).sum() * d_dir
    nrm = torch.linalg.norm(v).clamp_min(1e-12)
    return v / nrm


# ─────────────────────────────────────────────────────────────────────────────
#  Per-pair runner
# ─────────────────────────────────────────────────────────────────────────────

def behavior_label(text: str, gold_a: str, gold_b: str) -> str:
    a = bool(soft_match(text, gold_a))
    b = bool(soft_match(text, gold_b))
    if b and not a: return "b"
    if a and not b: return "a"
    if a and b:     return "ab"
    return "other"


def build_real_window(
    tau_down: int, n_layers: int, mode: str = "late_recollapse_band",
    half_width: int = 1, late_frac: float = 0.2,
    late_recollapse_min_frac: float = 0.75,
    tau_up: int = -1,
    R_per_layer: Optional[np.ndarray] = None,
) -> List[int]:
    """Translate ``--window_mode`` into a concrete list of layer indices.

    * ``late_recollapse_band`` (May-2026 default, §5.1)
        W = { ℓ : ℓ ≥ τ_i^↓  AND  ℓ / L ≥ late_recollapse_min_frac }
        Theorised as the post-recollapse answer-selection band.
    * ``tau_down``        — Apr-2026 surgical   W = {τ↓−1, τ↓, τ↓+1}
                            (kept as a robustness sanity)
    * ``tau_down_to_end`` — aggressive          W = [τ↓, L−1]
    * ``late_band``       — Step-2-motivated, τ-agnostic
                            W = last ``late_frac`` × L layers

    Experiment B (§3.2) — Mid-Layer State Protection:

    * ``evidence_peak``   — W = [l*, L−1]  where
        l* = argmax_{l ∈ [τ↑, τ↓)} R_{i,l}  (the mid-layer evidence peak).
        Requires ``tau_up`` and ``R_per_layer`` to be supplied.
    * ``full_layers``     — W = [0, L−1]  (early-protection control for §3.2).
    """
    if mode == "late_recollapse_band":
        if tau_down < 0:
            n_late = max(1, int(round((1.0 - late_recollapse_min_frac) * n_layers)))
            return list(range(n_layers - n_late, n_layers))
        lo = max(int(tau_down), int(round(late_recollapse_min_frac * n_layers)))
        return list(range(lo, n_layers))
    if mode == "tau_down":
        return make_window(tau_down, n_layers, half_width)
    if mode == "tau_down_to_end":
        if tau_down < 0:
            return []
        return list(range(max(0, tau_down), n_layers))
    if mode == "late_band":
        n_late = max(1, int(round(late_frac * n_layers)))
        return list(range(n_layers - n_late, n_layers))
    if mode == "evidence_peak":
        if tau_up < 0 or tau_down < 0 or tau_down <= tau_up:
            if tau_down >= 0:
                return list(range(max(0, tau_down), n_layers))
            return []
        if R_per_layer is None:
            return list(range(max(0, tau_down), n_layers))
        mid_range = list(range(tau_up, min(tau_down, len(R_per_layer))))
        if not mid_range:
            return list(range(max(0, tau_down), n_layers))
        l_star = max(mid_range, key=lambda l: float(R_per_layer[l]))
        return list(range(l_star, n_layers))
    if mode == "full_layers":
        return list(range(n_layers))
    raise ValueError(f"Unknown window_mode: {mode}")


@torch.no_grad()
def capture_per_layer_scalars(
    model, tokenizer, prompt: str, max_length: int, device: str,
    d_dir: torch.Tensor,
) -> Tuple[np.ndarray, int, int]:
    """One forward through ``prompt`` with capture-only hooks; returns
    (deltas[n_layers], target_pos, prompt_len).

    ``deltas[ℓ] = ⟨Δh^prompt_ℓ, d⟩`` at the readout token position
    (P − 1). Used by §5.3 excess intervention to obtain the s^0 baseline.
    """
    full_t, P = tokenize_with_truncation(tokenizer, prompt, max_length, device)
    target_pos = P - 1
    ctx = TrajectoryHookContext(
        model, target_pos=target_pos, target_layers=[],
        d_dir=d_dir, mode="noop", lam=0.0,
    )
    with ctx:
        _ = model(input_ids=full_t, use_cache=False)
    return ctx.deltas.copy(), target_pos, P


@torch.no_grad()
def run_one_pair(
    model, tokenizer,
    triplet: Dict[str, Any],
    tau_down: int, tau_up: int,
    n_layers: int,
    max_length: int, device: str,
    lam: float, gen_max_tokens: int,
    seed: int,
    do_off_window: bool, do_wrong_dir: bool,
    do_s_plus_preserve: bool,
    do_excess: bool = False,
    window_mode: str = "late_recollapse_band",
    late_frac: float = 0.2,
    late_recollapse_min_frac: float = 0.75,
    R_per_layer: Optional[np.ndarray] = None,
    do_full_layers_control: bool = False,
) -> Optional[Dict[str, Any]]:
    """Return per-condition results for one pair, or None if d_dir is undefined."""
    gold_a = triplet["gold_a"]
    gold_b = triplet["gold_b"]
    d_info = get_d_direction(tokenizer, model, gold_a, gold_b)
    if d_info is None:
        return None
    d_dir, a_div, b_div = d_info

    s_minus = triplet["s_minus"]["prompt"]
    s_plus  = triplet["s_plus"]["prompt"]
    s_null  = triplet["s_null"]["prompt"]

    # ── baseline (no hook) margin & generation under x⁻ ─────────────────────
    base_margin, base_argmax, base_P, _ = measure_post_margin(
        model, tokenizer, s_minus, max_length, device, a_div, b_div,
        hook_ctx=None,
    )
    base_text = greedy_with_hook(model, tokenizer, s_minus, max_length, device,
                                 hook_ctx=None, max_new_tokens=gen_max_tokens)
    base_label = behavior_label(base_text, gold_a, gold_b)

    # readout pos for hook
    target_pos = base_P - 1

    # ── windows ────────────────────────────────────────────────────────────
    W_real    = build_real_window(
        tau_down, n_layers,
        mode=window_mode, half_width=1, late_frac=late_frac,
        late_recollapse_min_frac=late_recollapse_min_frac,
        tau_up=tau_up, R_per_layer=R_per_layer,
    )
    W_early   = [0, 1, 2]
    W_late    = [n_layers - 3, n_layers - 2, n_layers - 1]
    W_tau_up  = make_window(tau_up,   n_layers, 1) if tau_up >= 0 else []
    W_random  = make_random_window(n_layers, len(W_real) or 3,
                                   exclude=W_real, seed=seed)
    # also expose a tau_down 3-layer window so the *crossing-point* sanity
    # is always reported alongside the (now-primary) late_recollapse band.
    W_tau_down_3 = make_window(tau_down, n_layers, 1)

    # ── condition factory ──────────────────────────────────────────────────
    out: Dict[str, Any] = {
        "gold_a": gold_a, "gold_b": gold_b,
        "tau_down": int(tau_down), "tau_up": int(tau_up),
        "W_real": W_real, "W_random": W_random, "W_tau_down_3": W_tau_down_3,
        "W_early": W_early, "W_late": W_late, "W_tau_up": W_tau_up,
        "a_div": a_div, "b_div": b_div,
        "n_layers": n_layers, "target_pos": target_pos,
        "base_margin":  base_margin, "base_label": base_label,
        "base_argmax":  base_argmax, "base_text": base_text,
    }

    # ── §5.3 capture s^0 baseline scalars on demand ────────────────────────
    s0_baseline_deltas: Optional[np.ndarray] = None
    if do_excess:
        try:
            s0_baseline_deltas, _, _ = capture_per_layer_scalars(
                model, tokenizer, s_null, max_length, device, d_dir,
            )
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            s0_baseline_deltas = None
    out["s0_baseline_available"] = int(s0_baseline_deltas is not None)

    def _run_cond(cond_name: str, layers: Sequence[int],
                  d_use: torch.Tensor, mode: str = "suppress_negative",
                  prompt: Optional[str] = None,
                  baseline_deltas: Optional[np.ndarray] = None,
                  base_margin_for_dm: Optional[float] = None) -> None:
        """One forward + one greedy under a hook with the given config.

        ``baseline_deltas`` (if not None) enables the §5.3 excess-suppression
        rule. ``base_margin_for_dm`` overrides the dM denominator (used when
        the prompt is s+ rather than s-)."""
        if not layers:
            out[f"{cond_name}_margin"]   = float("nan")
            out[f"{cond_name}_dM"]       = float("nan")
            out[f"{cond_name}_label"]    = ""
            out[f"{cond_name}_text"]     = ""
            out[f"{cond_name}_layers"]   = list(layers)
            out[f"{cond_name}_skipped"]  = 1
            return
        prompt_use = prompt if prompt is not None else s_minus
        bm = base_margin if base_margin_for_dm is None else base_margin_for_dm
        ctx_marg = TrajectoryHookContext(
            model, target_pos=target_pos, target_layers=layers,
            d_dir=d_use, mode=mode, lam=lam,
            baseline_deltas=baseline_deltas,
        )
        m, _, _, _ = measure_post_margin(
            model, tokenizer, prompt_use, max_length, device,
            a_div, b_div, hook_ctx=ctx_marg,
        )
        ctx_gen = TrajectoryHookContext(
            model, target_pos=target_pos, target_layers=layers,
            d_dir=d_use, mode=mode, lam=lam,
            baseline_deltas=baseline_deltas,
        )
        txt = greedy_with_hook(model, tokenizer, prompt_use, max_length, device,
                               hook_ctx=ctx_gen, max_new_tokens=gen_max_tokens)
        out[f"{cond_name}_margin"]  = float(m)
        out[f"{cond_name}_dM"]      = float(m - bm)
        out[f"{cond_name}_label"]   = behavior_label(txt, gold_a, gold_b)
        out[f"{cond_name}_text"]    = txt
        out[f"{cond_name}_layers"]  = list(layers)
        out[f"{cond_name}_skipped"] = 0
        out[f"{cond_name}_n_layers_in_W"] = len(layers)

    # ── primary intervention (real) ────────────────────────────────────────
    _run_cond("real",     W_real,   d_dir, mode="suppress_negative")
    _run_cond("noop",     W_real,   d_dir, mode="noop")          # λ ignored
    if do_wrong_dir:
        v_perp = random_unit_vector_orthogonal(d_dir, seed=seed + 7)
        _run_cond("wrong_dir", W_real, v_perp, mode="suppress_negative")
    if do_off_window:
        _run_cond("off_random", W_random, d_dir, mode="suppress_negative")
        _run_cond("off_early",  W_early,  d_dir, mode="suppress_negative")
        _run_cond("off_late",   W_late,   d_dir, mode="suppress_negative")
        _run_cond("off_tau_up", W_tau_up, d_dir, mode="suppress_negative")
    # always also report the τ↓ 3-layer variant (Apr-2026 spec sanity)
    if window_mode != "tau_down" and W_tau_down_3:
        _run_cond("tau_down3", W_tau_down_3, d_dir, mode="suppress_negative")
    # ── §5.3 excess intervention ──────────────────────────────────────────
    if do_excess and s0_baseline_deltas is not None:
        _run_cond(
            "real_excess", W_real, d_dir, mode="suppress_negative",
            baseline_deltas=s0_baseline_deltas,
        )
    # ── §3.2 full_layers early-protection control ─────────────────────────
    if do_full_layers_control:
        W_full = list(range(n_layers))
        _run_cond("full_layers", W_full, d_dir, mode="suppress_negative")
        out["W_full_layers"] = W_full

    # ── s⁺ preservation control (Control 4) ───────────────────────────────
    if do_s_plus_preserve:
        # Re-tokenise s+ to get its own readout pos.
        _full_t_plus, P_plus = tokenize_with_truncation(
            tokenizer, s_plus, max_length, device,
        )
        target_pos_plus = P_plus - 1
        # baseline for s+
        m_plus_base, _, _, _ = measure_post_margin(
            model, tokenizer, s_plus, max_length, device,
            a_div, b_div, hook_ctx=None,
        )
        base_text_plus = greedy_with_hook(
            model, tokenizer, s_plus, max_length, device,
            hook_ctx=None, max_new_tokens=gen_max_tokens,
        )

        def _run_s_plus(suffix: str, baseline_deltas: Optional[np.ndarray]):
            ctx_marg = TrajectoryHookContext(
                model, target_pos=target_pos_plus, target_layers=W_real,
                d_dir=d_dir, mode="suppress_negative", lam=lam,
                baseline_deltas=baseline_deltas,
            )
            m_plus_int, _, _, _ = measure_post_margin(
                model, tokenizer, s_plus, max_length, device,
                a_div, b_div, hook_ctx=ctx_marg,
            )
            ctx_gen = TrajectoryHookContext(
                model, target_pos=target_pos_plus, target_layers=W_real,
                d_dir=d_dir, mode="suppress_negative", lam=lam,
                baseline_deltas=baseline_deltas,
            )
            txt_plus = greedy_with_hook(
                model, tokenizer, s_plus, max_length, device,
                hook_ctx=ctx_gen, max_new_tokens=gen_max_tokens,
            )
            out[f"s_plus_int_margin{suffix}"] = float(m_plus_int)
            out[f"s_plus_int_dM{suffix}"]     = float(m_plus_int - m_plus_base)
            out[f"s_plus_int_label{suffix}"]  = behavior_label(
                txt_plus, gold_a, gold_b,
            )
            out[f"s_plus_int_text{suffix}"]   = txt_plus

        out["s_plus_base_margin"] = float(m_plus_base)
        out["s_plus_base_label"]  = behavior_label(base_text_plus, gold_a, gold_b)
        out["s_plus_base_text"]   = base_text_plus
        # full-suppression preservation
        _run_s_plus("", baseline_deltas=None)
        # §5.3 excess preservation — reuse the s^0 baseline already captured
        # for the s- excess condition. The semantics: at every layer ℓ,
        # subtract ⟨Δh^0_ℓ, d⟩ from the per-layer scalar before deciding
        # whether to suppress. For s+, this should leave the *evidence-induced*
        # push toward a alone whenever it's already accounted for by the
        # closed-book prior, i.e. ideally the s+ behaviour is preserved
        # better than under the full-suppression rule.
        if do_excess and s0_baseline_deltas is not None:
            _run_s_plus("_excess", baseline_deltas=s0_baseline_deltas)
    return out


# ─────────────────────────────────────────────────────────────────────────────
#  Aggregation across pairs
# ─────────────────────────────────────────────────────────────────────────────

def _bootstrap_mean_ci(x: np.ndarray, n_iters: int = 1000, seed: int = 0,
                       ) -> Tuple[float, float, float]:
    x = x[~np.isnan(x)]
    if x.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    boots = np.empty(n_iters, dtype=np.float64)
    for k in range(n_iters):
        idx = rng.integers(0, x.size, size=x.size)
        boots[k] = float(x[idx].mean())
    return float(x.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def _bootstrap_rate_ci(flags: np.ndarray, n_iters: int = 1000, seed: int = 0,
                       ) -> Tuple[float, float, float]:
    if flags.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    boots = np.empty(n_iters, dtype=np.float64)
    for k in range(n_iters):
        idx = rng.integers(0, flags.size, size=flags.size)
        boots[k] = float(flags[idx].mean())
    return (float(flags.mean()), float(np.percentile(boots, 2.5)),
            float(np.percentile(boots, 97.5)))


def aggregate(per_pair: List[Dict[str, Any]],
              conditions: List[str],
              n_boot: int = 1000, seed: int = 0,
              ) -> Dict[str, Any]:
    """Return per-condition rescue rate, ΔM mean ± CI, soft + hard endpoints."""
    summary: Dict[str, Any] = {"n_pairs": len(per_pair),
                                "conditions": {}}
    if not per_pair:
        return summary
    base_labels = np.array([p["base_label"] for p in per_pair], dtype=object)
    summary["base_labels_dist"] = {
        lab: int((base_labels == lab).sum()) for lab in np.unique(base_labels)
    }
    summary["base_margin_mean"] = float(np.mean(
        [p["base_margin"] for p in per_pair]))
    base_margin = np.array([p["base_margin"] for p in per_pair], dtype=np.float64)
    summary["base_margin_pos_share"] = float((base_margin > 0).mean())
    for cond in conditions:
        labs = np.array([p.get(f"{cond}_label", "") for p in per_pair],
                        dtype=object)
        skipped = np.array([p.get(f"{cond}_skipped", 1) for p in per_pair],
                           dtype=np.int32)
        # ── HARD endpoint: rescue (label changes from 'a' to 'b')
        base_was_a = (base_labels == "a")
        rescued = (labs == "b") & base_was_a & (skipped == 0)
        rescue_rate, rescue_lo, rescue_hi = _bootstrap_rate_ci(
            rescued.astype(np.float64), n_boot, seed,
        )
        # ── SOFT endpoint: ΔM and post-margin > 0
        dM = np.array([p.get(f"{cond}_dM", np.nan) for p in per_pair],
                      dtype=np.float64)
        dM[skipped == 1] = np.nan
        dM_mean, dM_lo, dM_hi = _bootstrap_mean_ci(dM, n_boot, seed)
        post_margin = np.array([p.get(f"{cond}_margin", np.nan) for p in per_pair],
                               dtype=np.float64)
        post_margin[skipped == 1] = np.nan
        # share of pairs where M_int > 0 (i.e. post-intervention sign flip)
        m_pos_arr = (post_margin > 0).astype(np.float64)
        m_pos_arr[skipped == 1] = np.nan
        flag_pos = m_pos_arr[~np.isnan(m_pos_arr)]
        sp_mean, sp_lo, sp_hi = _bootstrap_rate_ci(flag_pos, n_boot, seed)
        # share of pairs where ΔM > 0 (margin moved toward b at all)
        dM_pos = (dM > 0).astype(np.float64)
        dM_pos[skipped == 1] = np.nan
        flag_dM = dM_pos[~np.isnan(dM_pos)]
        dmp_mean, dmp_lo, dmp_hi = _bootstrap_rate_ci(flag_dM, n_boot, seed)
        # ── Sign-flip rate restricted to base-was-a pairs
        was_a_mask = base_was_a & (skipped == 0)
        if was_a_mask.any():
            sign_flip = (post_margin > 0) & was_a_mask
            sign_rate, sign_lo, sign_hi = _bootstrap_rate_ci(
                sign_flip[was_a_mask].astype(np.float64), n_boot, seed,
            )
        else:
            sign_rate, sign_lo, sign_hi = float("nan"), float("nan"), float("nan")
        labs_kept = labs[skipped == 0]
        lab_dist = {lab: int((labs_kept == lab).sum())
                    for lab in np.unique(labs_kept) if lab != ""}
        summary["conditions"][cond] = {
            "n_used":         int((skipped == 0).sum()),
            "n_skipped":      int((skipped == 1).sum()),
            "n_layers_in_W_mean": float(np.mean(
                [p.get(f"{cond}_n_layers_in_W", 0) for p in per_pair])),
            # HARD endpoints
            "rescue_rate":            rescue_rate,
            "rescue_rate_ci":         [rescue_lo, rescue_hi],
            "label_distribution":     lab_dist,
            # SOFT endpoints
            "deltaM_mean":            dM_mean,
            "deltaM_ci":              [dM_lo, dM_hi],
            "deltaM_pos_share":       dmp_mean,
            "deltaM_pos_share_ci":    [dmp_lo, dmp_hi],
            "post_margin_pos_share":  sp_mean,
            "post_margin_pos_share_ci":  [sp_lo, sp_hi],
            "sign_flip_on_basewas_a":      sign_rate,
            "sign_flip_on_basewas_a_ci":   [sign_lo, sign_hi],
        }
    # ── pre-registered HARD criteria (I1–I6) ───────────────────────────────
    real = summary["conditions"].get("real", {})
    rand = summary["conditions"].get("off_random", {})
    early = summary["conditions"].get("off_early", {})
    late  = summary["conditions"].get("off_late",  {})
    tup   = summary["conditions"].get("off_tau_up", {})
    wrong = summary["conditions"].get("wrong_dir", {})
    noop  = summary["conditions"].get("noop", {})
    summary["criteria_hard"] = {
        "I1_real_rescues":            bool(real.get("rescue_rate", 0) > 0.05),
        "I2_real_dM_pos":             bool(real.get("deltaM_mean", -1) > 0),
        "I3_real_gt_random":          bool(
            real.get("rescue_rate", 0) > rand.get("rescue_rate", 0)),
        "I4_real_gt_off_window":      bool(
            real.get("rescue_rate", 0) >
            max(early.get("rescue_rate", 0),
                late.get("rescue_rate", 0),
                tup.get("rescue_rate", 0),
                rand.get("rescue_rate", 0))),
        "I5_wrong_dir_no_rescue":     bool(
            wrong.get("rescue_rate", 1) <= max(0.05, real.get("rescue_rate", 0) * 0.5)),
        "I6_noop_no_rescue":          bool(
            noop.get("rescue_rate", 1) <= 0.02),
    }
    # ── §5.2 pre-registered SOFT criteria (S1–S5) ──────────────────────────
    def _ci_lo(d, k):  # safe access
        v = d.get(k);  return v[0] if isinstance(v, list) else float("nan")
    def _ci_hi(d, k):
        v = d.get(k);  return v[1] if isinstance(v, list) else float("nan")
    summary["criteria_soft"] = {
        # S1: real ΔM is significantly > 0 (CI lower bound > 0)
        "S1_real_dM_CI_above_0": bool(_ci_lo(real, "deltaM_ci") > 0),
        # S2: real ΔM > random off-window ΔM (point estimate)
        "S2_real_dM_gt_random":  bool(
            real.get("deltaM_mean", 0) > rand.get("deltaM_mean", 0)),
        # S3: noop ΔM is exactly 0 (sanity)
        "S3_noop_dM_zero":       bool(abs(noop.get("deltaM_mean", 99)) < 1e-6),
        # S4: wrong_dir ΔM does not exceed real ΔM
        "S4_real_dM_gt_wrong":   bool(
            real.get("deltaM_mean", 0) > wrong.get("deltaM_mean", 0)),
        # S5: real M_int > 0 share is non-trivial (≥ 10 %)
        "S5_post_margin_pos_share_ge_10pct": bool(
            real.get("post_margin_pos_share", 0) >= 0.10),
    }
    # backward-compat alias for older aggregator
    summary["criteria"] = summary["criteria_hard"]
    return summary


# ─────────────────────────────────────────────────────────────────────────────
#  Plotting
# ─────────────────────────────────────────────────────────────────────────────

def plot_summary(summary: Dict[str, Any], out_path: str, title: str) -> None:
    if not HAS_MPL:
        return
    conds = list(summary.get("conditions", {}).keys())
    if not conds:
        return
    rates = [summary["conditions"][c].get("rescue_rate", float("nan"))
             for c in conds]
    rate_ci_lo = [summary["conditions"][c].get("rescue_rate_ci", [np.nan, np.nan])[0]
                  for c in conds]
    rate_ci_hi = [summary["conditions"][c].get("rescue_rate_ci", [np.nan, np.nan])[1]
                  for c in conds]
    dM = [summary["conditions"][c].get("deltaM_mean", float("nan"))
          for c in conds]
    dM_lo = [summary["conditions"][c].get("deltaM_ci", [np.nan, np.nan])[0]
             for c in conds]
    dM_hi = [summary["conditions"][c].get("deltaM_ci", [np.nan, np.nan])[1]
             for c in conds]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    x = np.arange(len(conds))
    color_map = {
        "real": "#1f77b4",
        "noop": "#7f7f7f",
        "wrong_dir": "#9467bd",
        "off_random": "#d62728",
        "off_early":  "#d62728",
        "off_late":   "#d62728",
        "off_tau_up": "#d62728",
    }
    cs = [color_map.get(c, "#888") for c in conds]
    ax = axes[0]
    ax.bar(x, rates, color=cs, alpha=0.85,
           yerr=[np.array(rates) - np.array(rate_ci_lo),
                 np.array(rate_ci_hi) - np.array(rates)],
           capsize=3)
    ax.set_xticks(x); ax.set_xticklabels(conds, rotation=30, ha="right")
    ax.set_ylabel("RescueRate  (Pr[ŷ_int ≈ b | base ŷ ≈ a])")
    ax.set_title("Rescue rate by condition")
    ax.grid(True, axis="y", alpha=0.3)
    for k, r in enumerate(rates):
        if not np.isnan(r):
            ax.text(k, r + 0.01, f"{r:.2f}", ha="center", fontsize=8)

    ax = axes[1]
    ax.bar(x, dM, color=cs, alpha=0.85,
           yerr=[np.array(dM) - np.array(dM_lo),
                 np.array(dM_hi) - np.array(dM)],
           capsize=3)
    ax.axhline(0, color="gray", lw=0.6, ls="--")
    ax.set_xticks(x); ax.set_xticklabels(conds, rotation=30, ha="right")
    ax.set_ylabel("ΔM  =  M_post − M_baseline   (logits)")
    ax.set_title("Margin shift  (toward b > 0)")
    ax.grid(True, axis="y", alpha=0.3)

    plt.suptitle(title, fontweight="bold")
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.savefig(out_path, dpi=160, bbox_inches="tight"); plt.close()
    print(f"Saved: {out_path}")


def plot_dM_distributions(per_pair: List[Dict[str, Any]],
                          conditions: List[str], out_path: str, title: str,
                          ) -> None:
    if not HAS_MPL or not per_pair:
        return
    fig, axes = plt.subplots(1, len(conditions), figsize=(3.0 * len(conditions), 3.6),
                             sharey=True)
    if len(conditions) == 1:
        axes = [axes]
    for ax, cond in zip(axes, conditions):
        vals = np.array([p.get(f"{cond}_dM", np.nan) for p in per_pair],
                        dtype=np.float64)
        skipped = np.array([p.get(f"{cond}_skipped", 1) for p in per_pair],
                           dtype=np.int32)
        vals = vals[skipped == 0]
        vals = vals[~np.isnan(vals)]
        if vals.size == 0:
            ax.set_title(f"{cond}\n(empty)"); continue
        ax.hist(vals, bins=20, alpha=0.85)
        ax.axvline(0, color="gray", lw=0.6, ls="--")
        ax.set_xlabel("ΔM"); ax.set_title(f"{cond}\nmean={vals.mean():+.2f}")
        ax.grid(True, alpha=0.3)
    plt.suptitle(title, fontweight="bold")
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.savefig(out_path, dpi=160, bbox_inches="tight"); plt.close()
    print(f"Saved: {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Trajectory-guided causal intervention (Step 3, May-2026 spec)")
    p.add_argument("--model_name", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--model_short", default="qwen")
    p.add_argument("--device", default="cuda")
    p.add_argument("--torch_dtype", default="bfloat16",
                   choices=["float16", "bfloat16", "float32"])
    p.add_argument("--dataset", default="hotpot",
                   choices=["hotpot", "2wikimultihop", "musique",
                            "counterfact", "knowledge_conflict"])
    p.add_argument("--dataset_path", default="")
    p.add_argument("--dataset_config", default="distractor")
    p.add_argument("--ekc_root", default="outputs/ekc_matrix",
                   help="Root containing <cell>/ekc_per_pair.npz.")
    p.add_argument("--traj_root", default="outputs/ekc_trajectory",
                   help="Root containing <cell>/ekc_trajectory_per_pair.npz "
                        "(produced by ekc_trajectory_analysis.py).")
    p.add_argument("--tri_support_root", default="outputs/tri_support_matrix",
                   help="Root containing <cell>/tri_support_per_pair.jsonl "
                        "(used to rebuild prompts via explicit gold_b).")
    p.add_argument("--out_dir", default="",
                   help="Per-cell output dir. If empty, defaults to "
                        "outputs/ekc_trajectory_intervention/<model>_<dataset>.")
    p.add_argument("--scheme", default="mean",
                   choices=["mean", "sum", "div"],
                   help="Trajectory scheme used to read τ↑/τ↓ (default 'mean').")
    p.add_argument("--max_length", type=int, default=0)
    p.add_argument("--max_new_tokens", type=int, default=12,
                   help="Greedy-decode horizon for behavioral classification.")
    p.add_argument("--lam", type=float, default=1.0,
                   help="Suppression strength λ (1.0 = full removal of "
                        "negative-d component, per spec §3.4).")
    p.add_argument("--window_mode", default="late_recollapse_band",
                   choices=["late_recollapse_band", "tau_down",
                            "tau_down_to_end", "late_band",
                            "evidence_peak", "full_layers"],
                   help="'late_recollapse_band' (May-2026 default, §5.1): "
                        "{ℓ : ℓ ≥ τ_i^↓ AND ℓ/L ≥ --late_recollapse_min_frac}. "
                        "'tau_down' (Apr-2026 sanity): three-layer window "
                        "around τ_i^↓.  'tau_down_to_end': [τ_i^↓, L−1]. "
                        "'late_band': τ-agnostic last --late_frac fraction.")
    p.add_argument("--late_frac", type=float, default=0.2,
                   help="Fraction of layers used by --window_mode=late_band.")
    p.add_argument("--late_recollapse_min_frac", type=float, default=0.75,
                   help="Lower bound on ℓ/L for --window_mode=late_recollapse_band "
                        "(§5.1, default 0.75 = top 25%% of layers).")
    p.add_argument("--also_excess_intervention", action="store_true",
                   help="Also run §5.3 'real_excess' condition: suppress only "
                        "the toward-a residual update relative to the s^0 "
                        "baseline. Costs one extra forward (s^0) per pair.")
    p.add_argument("--also_full_layers_control", action="store_true",
                   help="§3.2 early-protection control: also run suppression "
                        "from layer 0 through L-1 (tests whether mid-layer "
                        "anchor matters vs blanket suppression).")
    p.add_argument("--n_pairs_max", type=int, default=80,
                   help="Cap on |C_recollapse| per cell (controls runtime).")
    p.add_argument("--n_pairs_o_control", type=int, default=40,
                   help="O-group control sample size.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n_bootstrap", type=int, default=1000)
    p.add_argument("--no_off_window", action="store_true",
                   help="Disable off-window controls (faster smoke run).")
    p.add_argument("--no_wrong_dir", action="store_true",
                   help="Disable wrong-direction control.")
    p.add_argument("--no_s_plus_preserve", action="store_true",
                   help="Disable s+ preservation control.")
    p.add_argument("--no_o_group", action="store_true",
                   help="Disable O-group control.")
    p.add_argument("--also_intervention_b", action="store_true",
                   help="ALSO run residual-stream patching from random F_N "
                        "donor + wrong-donor / null-donor controls "
                        "(Intervention B, off by default).")
    return p.parse_args()


def cell_name(short: str, dataset: str) -> str:
    return f"{short}_{dataset}"


def main() -> None:
    args = parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if args.max_length <= 0:
        args.max_length = _auto_max_length(args.dataset, args.model_name)
    cell = cell_name(args.model_short, args.dataset)
    out_dir = (args.out_dir
               or os.path.join("outputs/ekc_trajectory_intervention", cell))
    os.makedirs(out_dir, exist_ok=True)

    # ── load cached arrays ──────────────────────────────────────────────────
    ekc_npz   = os.path.join(args.ekc_root, cell, "ekc_per_pair.npz")
    traj_npz  = os.path.join(args.traj_root, cell, "ekc_trajectory_per_pair.npz")
    tri_jsonl = os.path.join(args.tri_support_root, cell,
                              "tri_support_per_pair.jsonl")
    for path in (ekc_npz, traj_npz, tri_jsonl):
        if not os.path.isfile(path):
            raise SystemExit(
                f"Missing cached input: {path}\n"
                f"Run prerequisite stages first."
            )
    print(f"Loading EKC arrays    : {ekc_npz}")
    ekc = np.load(ekc_npz, allow_pickle=True)
    # Per-layer R values needed for evidence_peak window mode (§3.2)
    R_scheme_key = f"R_{args.scheme}"
    ekc_R_per_layer = ekc[R_scheme_key] if R_scheme_key in ekc.files else None
    ekc_ids_arr = np.asarray(ekc["ids"], dtype=object)
    ekc_id_to_idx = {str(x): j for j, x in enumerate(ekc_ids_arr)}
    print(f"Loading trajectory    : {traj_npz}")
    traj = np.load(traj_npz, allow_pickle=True)
    print(f"Loading prompts (jsonl): {tri_jsonl}")
    responses = load_responses_from_jsonl(tri_jsonl)

    ids        = np.asarray(traj["ids"], dtype=object)
    sub_group  = np.asarray(traj.get(f"{args.scheme}_sub_group",
                                      traj.get("mean_sub_group")), dtype=object)
    tau_down   = np.asarray(traj.get(f"{args.scheme}_tau_down",
                                      traj.get("mean_tau_down")), dtype=np.int32)
    tau_up     = np.asarray(traj.get(f"{args.scheme}_tau_up",
                                      traj.get("mean_tau_up")), dtype=np.int32)
    group      = np.asarray(traj["group"], dtype=object)

    # ── load model ─────────────────────────────────────────────────────────
    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16,
             "float32": torch.float32}[args.torch_dtype]
    print(f"Loading model: {args.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name, torch_dtype=dtype, device_map=args.device,
        attn_implementation="eager", trust_remote_code=True,
    )
    model.eval()
    n_layers = len(find_decoder_layers(model))
    print(f"  n_layers = {n_layers}")

    # ── reconstruct triplets for the ids we'll use ─────────────────────────
    # Strategy: load_samples → rebuild via cached gold_b. We only need pairs
    # whose id is in the trajectory npz AND has a cached response with gold_b.
    needed_ids = set(str(i) for i in ids)
    print(f"Loading dataset samples (n_pairs >= {max(len(needed_ids), 500)})...")
    base_raw = load_samples(
        args.dataset, max(len(needed_ids), 500), args.seed,
        short_answer_max_words=5,
        dataset_path=args.dataset_path or None,
        dataset_config=args.dataset_config,
    )
    raw_by_id = {str(r["id"]): r for r in base_raw}
    triplet_by_id: Dict[str, Dict[str, Any]] = {}
    for sid in needed_ids:
        raw = raw_by_id.get(sid)
        if raw is None: continue
        resp = responses.get(sid)
        if resp is None: continue
        cached_b = (resp.get("gold_b") or "").strip()
        if not cached_b: continue
        t = rebuild_triplet_with_explicit_gold_b(raw, cached_b)
        if t is None: continue
        triplet_by_id[sid] = t
    print(f"  rebuilt {len(triplet_by_id)} triplets out of "
          f"{len(needed_ids)} needed.")

    # ── select target pair sets ────────────────────────────────────────────
    recoll_idx = [i for i in range(len(ids))
                   if str(sub_group[i]) == "C_recollapse"
                   and tau_down[i] >= 0 and str(ids[i]) in triplet_by_id]
    rng = random.Random(args.seed)
    rng.shuffle(recoll_idx)
    if args.n_pairs_max > 0 and len(recoll_idx) > args.n_pairs_max:
        recoll_idx = recoll_idx[: args.n_pairs_max]
    print(f"  C_recollapse usable: {len(recoll_idx)}")

    o_idx: List[int] = []
    if not args.no_o_group:
        o_pool = [i for i in range(len(ids)) if str(group[i]) == "O"
                  and str(ids[i]) in triplet_by_id]
        rng.shuffle(o_pool)
        if args.n_pairs_o_control > 0:
            o_pool = o_pool[: args.n_pairs_o_control]
        o_idx = o_pool
        print(f"  O-group usable    : {len(o_idx)}")

    # ── run on C_recollapse (main causal endpoint) ─────────────────────────
    per_pair_main: List[Dict[str, Any]] = []
    for k, i in enumerate(tqdm(recoll_idx, desc="C_recollapse")):
        sid = str(ids[i])
        triplet = triplet_by_id[sid]
        # §3.2: fetch per-layer R for evidence_peak window mode
        R_i = None
        if ekc_R_per_layer is not None and sid in ekc_id_to_idx:
            R_i = ekc_R_per_layer[ekc_id_to_idx[sid]]
        try:
            res = run_one_pair(
                model, tokenizer, triplet,
                tau_down=int(tau_down[i]), tau_up=int(tau_up[i]),
                n_layers=n_layers,
                max_length=args.max_length, device=args.device,
                lam=args.lam, gen_max_tokens=args.max_new_tokens,
                seed=args.seed + i,
                do_off_window=not args.no_off_window,
                do_wrong_dir=not args.no_wrong_dir,
                do_s_plus_preserve=not args.no_s_plus_preserve,
                do_excess=args.also_excess_intervention,
                window_mode=args.window_mode,
                late_frac=args.late_frac,
                late_recollapse_min_frac=args.late_recollapse_min_frac,
                R_per_layer=R_i,
                do_full_layers_control=args.also_full_layers_control,
            )
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            continue
        if res is None: continue
        res["id"] = sid
        per_pair_main.append(res)
        if torch.cuda.is_available() and (k + 1) % 8 == 0:
            torch.cuda.empty_cache()

    # ── O-group control (smaller suite: just 'real' and 'noop') ────────────
    per_pair_o: List[Dict[str, Any]] = []
    if o_idx:
        # For O pairs we don't have τ↓; use the median τ↓ from C_recollapse as
        # a fixed "what-if-they-were-recollapsing" surgical window.
        med_tau_down = int(np.median([tau_down[i] for i in recoll_idx]) if recoll_idx else 0)
        for k, i in enumerate(tqdm(o_idx, desc="O control")):
            sid = str(ids[i])
            triplet = triplet_by_id[sid]
            try:
                res = run_one_pair(
                    model, tokenizer, triplet,
                    tau_down=med_tau_down,
                    tau_up=int(tau_up[i]) if tau_up[i] >= 0 else -1,
                    n_layers=n_layers,
                    max_length=args.max_length, device=args.device,
                    lam=args.lam, gen_max_tokens=args.max_new_tokens,
                    seed=args.seed + i,
                    do_off_window=False,
                    do_wrong_dir=False,
                    do_s_plus_preserve=False,
                    do_excess=False,
                    window_mode=args.window_mode,
                    late_frac=args.late_frac,
                    late_recollapse_min_frac=args.late_recollapse_min_frac,
                )
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                continue
            if res is None: continue
            res["id"] = sid
            per_pair_o.append(res)
            if torch.cuda.is_available() and (k + 1) % 8 == 0:
                torch.cuda.empty_cache()

    # ── aggregate ──────────────────────────────────────────────────────────
    conds_main = ["real", "noop"]
    if not args.no_wrong_dir:    conds_main.append("wrong_dir")
    if not args.no_off_window:   conds_main += ["off_random", "off_early",
                                                 "off_late", "off_tau_up"]
    if args.window_mode != "tau_down":
        conds_main.append("tau_down3")
    if args.also_excess_intervention:
        conds_main.append("real_excess")
    if args.also_full_layers_control:
        conds_main.append("full_layers")
    summary_main = aggregate(per_pair_main, conds_main,
                             n_boot=args.n_bootstrap, seed=args.seed)
    summary_o = aggregate(per_pair_o, ["real", "noop"],
                          n_boot=args.n_bootstrap, seed=args.seed) if per_pair_o else {}

    # s+ preservation aggregate (separate, not in summary["conditions"])
    s_plus_block: Dict[str, Any] = {}
    if not args.no_s_plus_preserve and per_pair_main:
        labs_base = np.array([p.get("s_plus_base_label", "") for p in per_pair_main],
                             dtype=object)
        n = len(labs_base)
        n_base_a = int((labs_base == "a").sum())
        s_plus_block = {
            "n":                 n,
            "n_base_label_a":    n_base_a,
        }
        for suffix in ("", "_excess"):
            labs_int  = np.array(
                [p.get(f"s_plus_int_label{suffix}", "") for p in per_pair_main],
                dtype=object,
            )
            if not (labs_int != "").any():
                continue
            n_int_a  = int(((labs_base == "a") & (labs_int == "a")).sum())
            n_int_b  = int(((labs_base == "a") & (labs_int == "b")).sum())
            tag = "real" if suffix == "" else "real_excess"
            s_plus_block[tag] = {
                "preserve_a_share":  (n_int_a / max(1, n_base_a)),
                "broken_to_b_share": (n_int_b / max(1, n_base_a)),
                "dM_mean":           float(np.nanmean(
                    [p.get(f"s_plus_int_dM{suffix}", np.nan)
                     for p in per_pair_main])),
            }

    # ── plots ──────────────────────────────────────────────────────────────
    plot_summary(
        summary_main,
        out_path=os.path.join(out_dir, "fig_ekc_intervention_rescue.png"),
        title=(f"{cell}  Step 3  trajectory-guided intervention   "
               f"|C_recollapse|={len(per_pair_main)}"),
    )
    plot_dM_distributions(
        per_pair_main, conds_main,
        out_path=os.path.join(out_dir, "fig_ekc_intervention_margin_dist.png"),
        title=f"{cell}  Step 3  ΔM distribution by condition",
    )

    # ── persist ────────────────────────────────────────────────────────────
    npz_path = os.path.join(out_dir, "ekc_intervention_per_pair.npz")
    if per_pair_main:
        # flatten per-pair scalars for npz (skip nested lists / strings)
        keys_scalar = [
            "base_margin", "base_label",
            "tau_down", "tau_up", "s0_baseline_available",
            "s_plus_base_margin", "s_plus_base_label",
            "s_plus_int_margin", "s_plus_int_dM", "s_plus_int_label",
            "s_plus_int_margin_excess", "s_plus_int_dM_excess",
            "s_plus_int_label_excess",
        ]
        cond_scalar_keys = []
        for c in conds_main:
            cond_scalar_keys += [f"{c}_margin", f"{c}_dM",
                                  f"{c}_label", f"{c}_skipped"]
        all_keys = keys_scalar + cond_scalar_keys
        save_d: Dict[str, Any] = {}
        save_d["ids"] = np.array([p["id"] for p in per_pair_main], dtype=object)
        for k in all_keys:
            try:
                vals = np.array([p.get(k, np.nan) for p in per_pair_main])
            except Exception:
                continue
            save_d[k] = vals
        np.savez_compressed(npz_path, **save_d)
        print(f"Saved: {npz_path}")

    sj = os.path.join(out_dir, "ekc_intervention_summary.json")
    with open(sj, "w") as f:
        json.dump({
            "cell": cell, "model": args.model_name, "scheme": args.scheme,
            "n_layers": int(n_layers), "lam": float(args.lam),
            "window_mode": args.window_mode,
            "late_frac":   float(args.late_frac),
            "main_C_recollapse": summary_main,
            "o_group_control":   summary_o,
            "s_plus_preservation": s_plus_block,
        }, f, indent=2, default=lambda o: None if isinstance(o, float)
            and (math.isnan(o) or math.isinf(o)) else str(o))
    print(f"Saved: {sj}")

    # ── per-pair jsonl (for inspection) ────────────────────────────────────
    jl = os.path.join(out_dir, "ekc_intervention_per_pair.jsonl")
    with open(jl, "w") as f:
        for p in per_pair_main:
            # strip torch tensors etc. — everything in p is already json-safe
            f.write(json.dumps({k: (v if not isinstance(v, np.ndarray)
                                     else v.tolist())
                                for k, v in p.items()},
                                default=str) + "\n")
    print(f"Saved: {jl}")

    # ── console ────────────────────────────────────────────────────────────
    print("\n── Step 3 trajectory-guided intervention summary ─────────────")
    print(f"  window_mode = {args.window_mode}   |C_recollapse used| = "
          f"{summary_main.get('n_pairs', 0)}")
    print(f"  {'condition':>14}  {'rescue':>7}  {'ΔM':>8}  {'ΔM>0':>7}"
          f"  {'M_int>0':>8}  {'n_W':>5}")
    for c in conds_main:
        cs = summary_main["conditions"].get(c, {})
        print(f"  {c:>14}  "
              f"{cs.get('rescue_rate', float('nan')):>7.3f}  "
              f"{cs.get('deltaM_mean', float('nan')):>+8.3f}  "
              f"{cs.get('deltaM_pos_share', float('nan')):>7.3f}  "
              f"{cs.get('post_margin_pos_share', float('nan')):>8.3f}  "
              f"{cs.get('n_layers_in_W_mean', 0):>5.1f}")
    print()
    print("  HARD criteria (behavioural rescue):")
    for k, v in (summary_main.get("criteria_hard") or {}).items():
        print(f"    {k:<32} {'PASS' if v else 'FAIL'}")
    print("  SOFT criteria (margin / sign-flip):")
    for k, v in (summary_main.get("criteria_soft") or {}).items():
        print(f"    {k:<36} {'PASS' if v else 'FAIL'}")
    if s_plus_block:
        print("  s+ preservation:")
        for tag, body in s_plus_block.items():
            if not isinstance(body, dict): continue
            print(f"    {tag:<14}  preserve_a={body.get('preserve_a_share', 0):.2f}  "
                  f"broken_to_b={body.get('broken_to_b_share', 0):.2f}  "
                  f"ΔM={body.get('dM_mean', 0):+.3f}")
    if per_pair_o:
        cs = summary_o["conditions"].get("real", {})
        print("  O-group control:")
        print(f"    rescue={cs.get('rescue_rate', float('nan')):.3f}  "
              f"ΔM={cs.get('deltaM_mean', float('nan')):+.3f}  "
              f"M_int>0={cs.get('post_margin_pos_share', float('nan')):.3f}  "
              f"n={cs.get('n_used', 0)}")
    else:
        print("  O-group control: SKIPPED (no O rows in trajectory npz; "
              "rerun EKC main with --require_groups F_N,C,O for this cell)")


if __name__ == "__main__":
    main()
