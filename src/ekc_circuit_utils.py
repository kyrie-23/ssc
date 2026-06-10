"""
ekc_circuit_utils.py — Shared machinery for the EKC circuit-localization /
                        directional-KO / W_U-aligned resampling experiments.

This module is the only place where activation-level interventions live. The
three top-level scripts

    ekc_circuit_localize.py     (Step 1)
    ekc_circuit_knockout.py     (Step 2)
    ekc_circuit_resample.py     (Step 3)

share the following primitives:

  • Component decomposition at the *first divergent token* position via
    direct logit attribution under a per-position RMSNorm linearisation.

  • Directional knockout: subtracting only the component's projection onto
    the (b−a)-axis from its residual write at that position. The rest of
    the residual update is untouched, so this is a "directional" rather
    than a "destructive" ablation (sec 2.1 / 2.2).

  • W_U-aligned scalar interchange: replace a component's projection scalar
    with one taken from a different (source) prompt while keeping the
    residual axis fixed to the *target* example's (b−a)-direction. This is
    the right operation for Step 3 because b_i, a_i are the same across
    same-item counterfactuals (x+, x-, x0, x∅), which avoids the geometric
    invalidity of cross-example raw activation patching.

The first-divergent-token direction is the "div" scheme already validated
in the layerwise EKC analysis; multi-token mean/sum scoring is supported
as a robustness variant via the `--scoring` flag of each top-level script.

Conventions
-----------
Throughout this module, ``u_diff_eff(h)`` denotes the residual-space vector
``v`` such that for any small Δ added to ``h``,

    Δ(logit_b - logit_a) ≈ <v, Δ>

up to first order in Δ. For RMSNorm + Linear lm_head this evaluates to

    v = (γ ⊙ (W_U[b] - W_U[a])) / rms(h)
        − ((v_raw · h) / (d · rms(h)²)) · h        # off-projection from h

(see e.g. nostalgebraist's "logit lens" notes, or TransformerLens'
DLA conventions). For LayerNorm there is an additional centering step;
we autodetect.
"""
from __future__ import annotations

import json
import math
import os
import random
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn


# ─────────────────────────────────────────────────────────────────────────────
#  Component metadata
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Component:
    kind:  str          # "head" | "mlp"
    layer: int
    head:  Optional[int] = None      # only set for "head"

    def key(self) -> str:
        if self.kind == "head":
            return f"L{self.layer}.H{self.head}"
        return f"L{self.layer}.MLP"

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Component":
        return cls(kind=d["kind"], layer=int(d["layer"]),
                   head=(int(d["head"]) if d.get("head") is not None else None))

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ─────────────────────────────────────────────────────────────────────────────
#  Architecture probes  (LLaMA / Qwen2 / Mistral all use the same names)
# ─────────────────────────────────────────────────────────────────────────────

def find_decoder_layers(model: nn.Module) -> List[nn.Module]:
    base = getattr(model, "model", model)
    layers = getattr(base, "layers", None)
    if layers is None:
        raise RuntimeError("Could not locate decoder layers (model.model.layers).")
    return list(layers)


def find_final_norm(model: nn.Module) -> Optional[nn.Module]:
    base = getattr(model, "model", model)
    for attr in ("norm", "final_layer_norm", "ln_f"):
        ln = getattr(base, attr, None)
        if ln is not None:
            return ln
    return None


def find_lm_head(model: nn.Module) -> nn.Linear:
    return model.get_output_embeddings()


def get_n_heads_d_head(layer: nn.Module) -> Tuple[int, int]:
    """Return (n_heads, d_head). Falls back to deriving from o_proj weight."""
    attn = layer.self_attn
    n_heads = getattr(attn, "num_heads", None) or getattr(attn, "num_attention_heads", None)
    head_dim = getattr(attn, "head_dim", None)
    if n_heads is None or head_dim is None:
        # o_proj.weight: (d_model, n_heads * d_head)
        d_model, hd_total = attn.o_proj.weight.shape
        if head_dim is None and n_heads is not None:
            head_dim = hd_total // n_heads
        elif n_heads is None and head_dim is not None:
            n_heads = hd_total // head_dim
        else:
            # last resort: assume d_head=128 (LLaMA-3 / Qwen2.5 convention)
            head_dim = 128
            n_heads = hd_total // head_dim
    return int(n_heads), int(head_dim)


def is_rms_norm(module: nn.Module) -> bool:
    name = type(module).__name__.lower()
    return ("rms" in name) or (not hasattr(module, "bias") and not hasattr(module, "running_mean"))


# ─────────────────────────────────────────────────────────────────────────────
#  RMSNorm linearisation: residual-space vector v such that Δlogit ≈ <v, Δ>
# ─────────────────────────────────────────────────────────────────────────────

def compute_u_diff_eff(
    final_norm: nn.Module,
    h_at_pos: torch.Tensor,           # (d_model,) the *full* final residual
    W_U_b_minus_a: torch.Tensor,      # (d_model,) row of W_U
    eps: Optional[float] = None,
) -> torch.Tensor:
    """
    Closed-form first-order direction v in residual space such that
        Δ(logit_b − logit_a) ≈ <v, Δ>
    when a small Δ is added to ``h_at_pos`` *before* the final norm.

    For RMSNorm  RMS(h) = γ ⊙ h / rms(h)  with rms(h) = sqrt(mean(h²) + eps):
        Jacobian J(h) = γ/rms(h) * (I − (1/d) (h h^T) / rms(h)²)
        v = J(h)^T (W_U[b] - W_U[a])
          = (γ ⊙ (W_U[b]-W_U[a])) / rms(h)
            − ((1/d) (h · v_raw) / rms(h)²) · h

    For LayerNorm there is an additional centering step γ ⊙ ((h-μ)/σ);
    autodetected via the presence of ``bias`` / running stats.

    Returns v in residual-stream coordinates (the same dtype/device as h).
    """
    γ = final_norm.weight.detach().to(h_at_pos.dtype)              # (d,)
    eps_val = float(eps if eps is not None else getattr(final_norm, "variance_epsilon", 1e-6))
    d_model = h_at_pos.shape[-1]

    if is_rms_norm(final_norm):
        rms = torch.sqrt((h_at_pos ** 2).mean() + eps_val)         # scalar
        v_raw = (γ * W_U_b_minus_a) / rms                          # (d,)
        proj = (v_raw * h_at_pos).sum() / (rms * rms * d_model)    # scalar
        v = v_raw - proj * h_at_pos
        return v
    # LayerNorm path
    μ = h_at_pos.mean()
    var = h_at_pos.var(unbiased=False)
    σ = torch.sqrt(var + eps_val)
    v_raw = (γ * W_U_b_minus_a) / σ
    # Subtract mean to account for the centering operation (so <v_centered, 1>=0).
    v = v_raw - v_raw.mean()
    return v


# ─────────────────────────────────────────────────────────────────────────────
#  Residual decomposer
# ─────────────────────────────────────────────────────────────────────────────

class CircuitDecomposer:
    """One-pass capture of every attention head's and every MLP's residual
    write at a single token position, plus on-the-fly directional intervention.

    Usage (capture only)::

        dec = CircuitDecomposer(model)
        with dec.capture(target_pos):
            model(input_ids)
        head_writes = dec.head_writes   # (L, H, d_model) torch.float32
        mlp_writes  = dec.mlp_writes    # (L, d_model)
        h_final     = dec.final_residual  # (d_model,)

    Usage (capture + directional KO of a set of components, applied at the
    same target position; returns the per-component scalars they would have
    contributed under no intervention)::

        dec = CircuitDecomposer(model)
        with dec.directional_ko(target_pos, u_diff_dir,
                                 components_to_ko=[...]):
            out = model(input_ids)

    The "directional KO" subtracts each selected component's projection onto
    ``u_diff_dir`` from its residual write at ``target_pos``. After this,
    ``<u_diff_dir, write_KO> == 0`` for every selected component.
    """

    def __init__(self, model: nn.Module):
        self.model = model
        self.layers = find_decoder_layers(model)
        self.n_layers = len(self.layers)
        self.n_heads, self.d_head = get_n_heads_d_head(self.layers[0])
        self.d_model = self.layers[0].self_attn.o_proj.weight.shape[0]
        self.device = self.layers[0].self_attn.o_proj.weight.device
        # Storage filled on each call.
        self.head_writes: Optional[torch.Tensor] = None
        self.mlp_writes:  Optional[torch.Tensor] = None
        self.final_residual: Optional[torch.Tensor] = None
        self._handles: List[Any] = []

    # ── private helpers ──────────────────────────────────────────────────────

    def _attach_capture_hooks(self, target_pos: int) -> None:
        """Read-only hooks for the residual writes at ``target_pos``."""
        H, D = self.n_heads, self.d_head
        self.head_writes = torch.zeros(self.n_layers, H, self.d_model,
                                       dtype=torch.float32, device=self.device)
        self.mlp_writes  = torch.zeros(self.n_layers, self.d_model,
                                       dtype=torch.float32, device=self.device)

        for ell, layer in enumerate(self.layers):
            o_proj = layer.self_attn.o_proj
            mlp_dn = layer.mlp.down_proj

            def _make_attn_hook(ell_idx: int, oproj: nn.Linear):
                W = oproj.weight  # (d_model, H*D)
                def hook(_mod, inputs):
                    head_in = inputs[0]                        # (B, T, H*D)
                    if head_in.shape[1] <= target_pos:
                        return
                    h_at = head_in[0, target_pos, :].detach()  # (H*D,)
                    h_per = h_at.view(H, D)
                    # Per-head residual write: head_in_h @ o_proj_per_head_W.T
                    # o_proj.weight is (d_model, H*D); slice columns per head.
                    W_per = W.view(self.d_model, H, D).permute(1, 0, 2)  # (H, d_model, D)
                    writes = torch.einsum("hd,hkd->hk", h_per.to(W_per.dtype), W_per)
                    self.head_writes[ell_idx].copy_(writes.to(torch.float32))
                return hook
            self._handles.append(o_proj.register_forward_pre_hook(_make_attn_hook(ell, o_proj)))

            def _make_mlp_hook(ell_idx: int):
                def hook(_mod, _inputs, output):
                    if output.shape[1] <= target_pos:
                        return
                    self.mlp_writes[ell_idx].copy_(
                        output[0, target_pos, :].detach().to(torch.float32)
                    )
                return hook
            self._handles.append(mlp_dn.register_forward_hook(_make_mlp_hook(ell)))

        # Capture the post-final-norm residual (as input to lm_head) too.
        # We hook the final norm's input; the *output* is what feeds lm_head.
        ln_f = find_final_norm(self.model)
        if ln_f is not None:
            def _final_hook(_mod, inputs):
                x = inputs[0]
                if x.dim() < 3 or x.shape[1] <= target_pos:
                    return
                self.final_residual = x[0, target_pos, :].detach().to(torch.float32)
            self._handles.append(ln_f.register_forward_pre_hook(_final_hook))

    def _attach_ko_hooks(
        self, target_pos: int,
        head_to_ko: List[Tuple[int, int]],
        mlp_to_ko: List[int],
        u_diff_dir: torch.Tensor,         # (d_model,) the residual-space direction
        also_capture: bool = True,
        # for "wrong-side" or "sign-flipped" controls: optionally pass a
        # second direction along which to ALSO read scalars without ablating
        record_other_dir: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Attach hooks that

           1. record each component's scalar projection onto u_diff_dir
              at ``target_pos`` (this is `s_c` in the doc-strings above),
           2. subtract `s_c · u_diff_dir / ||u_diff_dir||²` from its
              residual write at that position (so post-KO `<u_diff_dir, write>=0`).

        Components NOT in head_to_ko / mlp_to_ko are left untouched but their
        scalars are still recorded for downstream analysis.
        """
        H, D = self.n_heads, self.d_head
        self.head_writes = torch.zeros(self.n_layers, H, dtype=torch.float32,
                                       device=self.device)
        self.mlp_writes  = torch.zeros(self.n_layers, dtype=torch.float32,
                                       device=self.device)
        head_other = (torch.zeros(self.n_layers, H, dtype=torch.float32, device=self.device)
                      if record_other_dir is not None else None)
        mlp_other  = (torch.zeros(self.n_layers, dtype=torch.float32, device=self.device)
                      if record_other_dir is not None else None)

        u_dir = u_diff_dir.to(torch.float32)
        u_norm_sq = (u_dir * u_dir).sum().clamp_min(1e-12)
        u_other = (record_other_dir.to(torch.float32)
                   if record_other_dir is not None else None)

        head_ko_set = set(head_to_ko)
        mlp_ko_set  = set(mlp_to_ko)

        for ell, layer in enumerate(self.layers):
            o_proj = layer.self_attn.o_proj
            mlp_dn = layer.mlp.down_proj

            def _make_attn_hook(ell_idx: int, oproj: nn.Linear):
                W = oproj.weight  # (d_model, H*D)
                W_per = W.view(self.d_model, H, D).permute(1, 0, 2)  # (H, d_model, D)
                # Pre-compute per-head u_h:  u_h = W_per[h]^T @ u_dir  ∈ R^D
                u_h = torch.einsum("hkd,k->hd", W_per.to(torch.float32), u_dir)  # (H, D)
                u_h_other = (
                    torch.einsum("hkd,k->hd", W_per.to(torch.float32), u_other)
                    if u_other is not None else None
                )

                def hook(_mod, inputs, output):
                    if output.shape[1] <= target_pos:
                        return None
                    head_in = inputs[0]                          # (B, T, H*D)
                    h_at = head_in[0, target_pos, :].detach()   # (H*D,)
                    h_per = h_at.view(H, D).to(torch.float32)   # (H, D)
                    s = (h_per * u_h).sum(-1)                   # (H,)  per-head scalar
                    self.head_writes[ell_idx].copy_(s)
                    if head_other is not None:
                        head_other[ell_idx].copy_((h_per * u_h_other).sum(-1))
                    if not head_ko_set:
                        return None
                    # Build correction at target_pos only.
                    # output: (B, T, d_model). Subtract Σ_{h ∈ KO} s_h · u_dir/||u_dir||².
                    correction = torch.zeros_like(output[0, target_pos, :])
                    for (l_, h_) in head_ko_set:
                        if l_ != ell_idx:
                            continue
                        correction = correction + (s[h_] / u_norm_sq) * u_dir.to(correction.dtype)
                    new_out = output.clone()
                    new_out[0, target_pos, :] = new_out[0, target_pos, :] - correction.to(new_out.dtype)
                    return new_out
                return hook
            self._handles.append(o_proj.register_forward_hook(_make_attn_hook(ell, o_proj)))

            def _make_mlp_hook(ell_idx: int):
                def hook(_mod, inputs, output):
                    if output.shape[1] <= target_pos:
                        return None
                    r = output[0, target_pos, :].detach().to(torch.float32)
                    s = float((r * u_dir).sum())
                    self.mlp_writes[ell_idx].copy_(torch.tensor(s, device=self.device))
                    if mlp_other is not None:
                        mlp_other[ell_idx].copy_(torch.tensor(float((r * u_other).sum()),
                                                              device=self.device))
                    if ell_idx not in mlp_ko_set:
                        return None
                    correction = (s / float(u_norm_sq.item())) * u_dir.to(output.dtype)
                    new_out = output.clone()
                    new_out[0, target_pos, :] = new_out[0, target_pos, :] - correction
                    return new_out
                return hook
            self._handles.append(mlp_dn.register_forward_hook(_make_mlp_hook(ell)))

        # Also record the final residual (post-norm input) for diagnostic use.
        ln_f = find_final_norm(self.model)
        if ln_f is not None:
            def _final_hook(_mod, inputs):
                x = inputs[0]
                if x.shape[1] <= target_pos:
                    return
                self.final_residual = x[0, target_pos, :].detach().to(torch.float32)
            self._handles.append(ln_f.register_forward_pre_hook(_final_hook))

        return {"head_other": head_other, "mlp_other": mlp_other,
                "u_norm_sq": float(u_norm_sq.item())}

    def _detach(self) -> None:
        for h in self._handles:
            try:
                h.remove()
            except Exception:
                pass
        self._handles = []

    # ── context managers ─────────────────────────────────────────────────────

    class _CM:
        def __init__(self, dec, attach_fn):
            self.dec = dec
            self.attach_fn = attach_fn
            self.extra: Dict[str, Any] = {}
        def __enter__(self):
            self.extra = self.attach_fn() or {}
            self.dec._extra = self.extra
            return self.dec
        def __exit__(self, exc_type, exc_val, exc_tb):
            self.dec._detach()

    def capture(self, target_pos: int):
        return CircuitDecomposer._CM(self, lambda: self._attach_capture_hooks(target_pos))

    def directional_ko(
        self, target_pos: int,
        u_diff_dir: torch.Tensor,
        head_to_ko: Sequence[Tuple[int, int]] = (),
        mlp_to_ko:  Sequence[int]              = (),
        record_other_dir: Optional[torch.Tensor] = None,
    ):
        return CircuitDecomposer._CM(
            self,
            lambda: self._attach_ko_hooks(
                target_pos, list(head_to_ko), list(mlp_to_ko), u_diff_dir,
                record_other_dir=record_other_dir,
            ),
        )

    def directional_inject(
        self, target_pos: int,
        u_diff_dir: torch.Tensor,
        head_inject: Sequence[Tuple[int, int, float]] = (),
        mlp_inject:  Sequence[Tuple[int, float]]      = (),
    ):
        """Replace each named component's u_diff_dir-projection at target_pos
        with a *target* scalar (in logit-difference units). Implemented as:

            r_c → r_c + (s_target - s_current) · u_diff_dir / ||u_diff_dir||²

        Used by Step 3 (resampling); after this hook fires, the component's
        contribution to logit_b - logit_a equals ``s_target``.
        """
        head_map = {(int(l), int(h)): float(s) for (l, h, s) in head_inject}
        mlp_map  = {int(l): float(s) for (l, s) in mlp_inject}

        H, D = self.n_heads, self.d_head
        self.head_writes = torch.zeros(self.n_layers, H, dtype=torch.float32,
                                       device=self.device)
        self.mlp_writes  = torch.zeros(self.n_layers, dtype=torch.float32,
                                       device=self.device)
        u_dir = u_diff_dir.to(torch.float32)
        u_norm_sq = (u_dir * u_dir).sum().clamp_min(1e-12)

        def attach():
            for ell, layer in enumerate(self.layers):
                o_proj = layer.self_attn.o_proj
                mlp_dn = layer.mlp.down_proj

                def _make_attn(ell_idx, oproj):
                    W = oproj.weight
                    W_per = W.view(self.d_model, H, D).permute(1, 0, 2)
                    u_h = torch.einsum("hkd,k->hd", W_per.to(torch.float32), u_dir)

                    def hook(_mod, inputs, output):
                        if output.shape[1] <= target_pos:
                            return None
                        head_in = inputs[0]
                        h_at = head_in[0, target_pos, :].detach()
                        h_per = h_at.view(H, D).to(torch.float32)
                        s = (h_per * u_h).sum(-1)
                        self.head_writes[ell_idx].copy_(s)
                        # apply injection
                        delta = torch.zeros_like(output[0, target_pos, :], dtype=torch.float32)
                        any_inject = False
                        for h_ in range(H):
                            key = (ell_idx, h_)
                            if key in head_map:
                                ds = head_map[key] - float(s[h_])
                                delta = delta + (ds / float(u_norm_sq.item())) * u_dir
                                any_inject = True
                        if not any_inject:
                            return None
                        new_out = output.clone()
                        new_out[0, target_pos, :] = new_out[0, target_pos, :] + delta.to(new_out.dtype)
                        return new_out
                    return hook
                self._handles.append(o_proj.register_forward_hook(_make_attn(ell, o_proj)))

                def _make_mlp(ell_idx):
                    def hook(_mod, inputs, output):
                        if output.shape[1] <= target_pos:
                            return None
                        r = output[0, target_pos, :].detach().to(torch.float32)
                        s = float((r * u_dir).sum())
                        self.mlp_writes[ell_idx].copy_(torch.tensor(s, device=self.device))
                        if ell_idx not in mlp_map:
                            return None
                        ds = mlp_map[ell_idx] - s
                        delta = (ds / float(u_norm_sq.item())) * u_dir
                        new_out = output.clone()
                        new_out[0, target_pos, :] = new_out[0, target_pos, :] + delta.to(new_out.dtype)
                        return new_out
                    return hook
                self._handles.append(mlp_dn.register_forward_hook(_make_mlp(ell)))
            return None

        return CircuitDecomposer._CM(self, attach)


# ─────────────────────────────────────────────────────────────────────────────
#  Sparse component selection
# ─────────────────────────────────────────────────────────────────────────────

def select_sparse_top(
    scores: np.ndarray,        # (M,) signed contribution; positive = on-side
    keys:   List[Component],   # length M, parallel to scores
    mass_frac: float = 0.8,
    cap: int = 10,
) -> List[Component]:
    """Pre-specified rule: smallest set of components whose positive-score sum
    explains ≥ ``mass_frac`` of the total positive-score mass on the
    localization split, capped at ``cap`` per side.

    Components with a non-positive score are never selected.
    """
    pos_mask = scores > 0
    pos_idx = np.where(pos_mask)[0]
    if pos_idx.size == 0:
        return []
    pos_scores = scores[pos_idx]
    order = np.argsort(-pos_scores)            # descending
    sorted_scores = pos_scores[order]
    total = float(sorted_scores.sum())
    if total <= 0:
        return []
    csum = np.cumsum(sorted_scores)
    n_needed = int(np.searchsorted(csum, mass_frac * total) + 1)
    n_keep = min(n_needed, cap, len(order))
    chosen = [keys[int(pos_idx[order[k]])] for k in range(n_keep)]
    return chosen


# ─────────────────────────────────────────────────────────────────────────────
#  Random matched controls
# ─────────────────────────────────────────────────────────────────────────────

def random_matched_components(
    target: List[Component],
    all_components: List[Component],
    seed: int = 0,
) -> List[Component]:
    """Return |target| random components matched by `kind` and `layer` (when
    possible). Falls back to same-kind, any-layer."""
    rng = random.Random(seed)
    out: List[Component] = []
    used = set()
    by_kind_layer: Dict[Tuple[str, int], List[Component]] = {}
    by_kind: Dict[str, List[Component]] = {}
    for c in all_components:
        by_kind_layer.setdefault((c.kind, c.layer), []).append(c)
        by_kind.setdefault(c.kind, []).append(c)
    for c in target:
        candidates = [x for x in by_kind_layer.get((c.kind, c.layer), [])
                      if x not in target and x.key() not in used]
        if not candidates:
            candidates = [x for x in by_kind.get(c.kind, [])
                          if x not in target and x.key() not in used]
        if not candidates:
            continue
        chosen = rng.choice(candidates)
        used.add(chosen.key())
        out.append(chosen)
    return out


def all_components(n_layers: int, n_heads: int) -> List[Component]:
    out: List[Component] = []
    for ell in range(n_layers):
        for h in range(n_heads):
            out.append(Component(kind="head", layer=ell, head=h))
        out.append(Component(kind="mlp", layer=ell))
    return out


# ─────────────────────────────────────────────────────────────────────────────
#  Deterministic 50/25/25 split of pair ids
# ─────────────────────────────────────────────────────────────────────────────

def split_ids_strat(
    ids: Sequence[str],
    groups: Sequence[str],
    fractions: Tuple[float, float, float] = (0.5, 0.25, 0.25),
    seed: int = 7,
) -> Dict[str, List[str]]:
    """Stratified by ``groups``. Returns dict with keys
    ``localization`` / ``intervention`` / ``resampling``."""
    assert abs(sum(fractions) - 1.0) < 1e-6
    rng = random.Random(seed)
    out = {"localization": [], "intervention": [], "resampling": []}
    by_group: Dict[str, List[str]] = {}
    for sid, g in zip(ids, groups):
        by_group.setdefault(g, []).append(str(sid))
    for g, sids in by_group.items():
        sids = list(sids)
        rng.shuffle(sids)
        n = len(sids)
        n_loc  = int(round(n * fractions[0]))
        n_int  = int(round(n * fractions[1]))
        loc = sids[:n_loc]
        intr = sids[n_loc:n_loc + n_int]
        res = sids[n_loc + n_int:]
        out["localization"].extend(loc)
        out["intervention"].extend(intr)
        out["resampling"].extend(res)
    for k in out:
        out[k].sort()
    return out


# ─────────────────────────────────────────────────────────────────────────────
#  Tokenisation + prompt-pos helpers
# ─────────────────────────────────────────────────────────────────────────────

def tokenize_with_truncation(
    tokenizer, prompt: str, max_length: int, device: str,
) -> Tuple[torch.Tensor, int]:
    p_ids = tokenizer.encode(prompt, add_special_tokens=True, truncation=False)
    if len(p_ids) > max_length - 1:
        p_ids = p_ids[-(max_length - 1):]
    full_t = torch.tensor([p_ids], device=device, dtype=torch.long)
    return full_t, len(p_ids)


def candidate_first_div_token_ids(
    tokenizer, cand_a: str, cand_b: str,
) -> Tuple[int, int, int]:
    """Return (a_div, b_div, lcp). For lcp == 0 the divergent tokens are the
    first tokens of each candidate (no shared prefix)."""
    a_ids = tokenizer.encode(" " + cand_a.strip(), add_special_tokens=False) \
        or tokenizer.encode(cand_a.strip(), add_special_tokens=False)
    b_ids = tokenizer.encode(" " + cand_b.strip(), add_special_tokens=False) \
        or tokenizer.encode(cand_b.strip(), add_special_tokens=False)
    lcp = 0
    while lcp < min(len(a_ids), len(b_ids)) and a_ids[lcp] == b_ids[lcp]:
        lcp += 1
    if lcp >= len(a_ids) or lcp >= len(b_ids):
        return -1, -1, lcp
    return int(a_ids[lcp]), int(b_ids[lcp]), int(lcp)


# ─────────────────────────────────────────────────────────────────────────────
#  IO: load EKC cell, find prompts via reuse-jsonl, write JSON
# ─────────────────────────────────────────────────────────────────────────────

def load_npz_cell(npz_path: str) -> Dict[str, Any]:
    z = np.load(npz_path, allow_pickle=True)
    return {k: z[k] for k in z.files}


def write_json(obj: Any, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    def _safe(x):
        if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
            return None
        if isinstance(x, dict):
            return {k: _safe(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [_safe(v) for v in x]
        if isinstance(x, np.ndarray):
            return _safe(x.tolist())
        if isinstance(x, (np.floating, np.integer, np.bool_)):
            return _safe(x.item())
        return x
    with open(path, "w") as f:
        json.dump(_safe(obj), f, indent=2, allow_nan=False)


# ─────────────────────────────────────────────────────────────────────────────
#  Late-band index helper (mirrors ekc_robustness.py)
# ─────────────────────────────────────────────────────────────────────────────

def late_band_indices(L: int, tail_frac: float = 0.8) -> np.ndarray:
    if L <= 1:
        return np.array([0])
    threshold = tail_frac * (L - 1)
    idx = np.array([ell for ell in range(L) if ell >= threshold], dtype=int)
    if idx.size == 0:
        idx = np.array([L - 1], dtype=int)
    return idx
