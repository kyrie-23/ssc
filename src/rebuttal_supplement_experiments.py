"""
Run rebuttal-oriented supplementary experiments for the EKC paper.

This script is intentionally a "full package" rather than a tiny wrapper. It
uses the cached EKC/trajectory/tri-support outputs already produced by the
main pipeline, then runs the extra checks listed in rebuttal.md:

  1. Balanced/O-free margin probes, O-ratio sweep, class-weighted Ridge,
     resampling seeds, V pairwise cosine, train-F/test-C and train-C/test-F.
  2. Output-independent evidence directions from paired states.
  3. Train-split-only prototype geometry ("NC-style", without assuming true
     neural collapse when class support is weak), including fixed-prototype
     evaluation after D suppression.
  4. Negative-D layer distribution and top-k/window ablations.
  5. Additive V/D interventions with matched perturbation norm, plus
     same-example evidence-difference patching.
  6. Rescue-ceiling geometry: b rank/probability, b-neighbor probability,
     unembedding cosine to wrong outputs, and a second-stage D2 direction.

The script writes JSON/JSONL/NPZ summaries under
outputs/rebuttal_supplements/<cell> by default.

Example:
    cd src
    python rebuttal_supplement_experiments.py \
      --model_name Qwen/Qwen2.5-7B-Instruct \
      --model_short qwen \
      --dataset counterfact \
      --out_dir ../outputs/rebuttal_supplements/qwen_counterfact \
      --experiments all \
      --n_probe_per_group 120 \
      --n_intervention_pairs 25
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from sklearn.linear_model import Ridge
    from sklearn.metrics import roc_auc_score
    HAS_SKLEARN_METRICS = True
except ImportError:
    Ridge = None
    HAS_SKLEARN_METRICS = False

try:
    from scipy.stats import spearmanr
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False

from multihop_data_loader import load_samples
from layer_tri_support import _auto_max_length
from hotpot_support_experiment import soft_match
from evidence_knowledge_competition import (
    load_responses_from_jsonl,
    rebuild_triplet_with_explicit_gold_b,
)
from ekc_circuit_utils import (
    candidate_first_div_token_ids,
    find_decoder_layers,
    find_final_norm,
    find_lm_head,
    tokenize_with_truncation,
)
from ekc_trajectory_intervention import (
    TrajectoryHookContext,
    behavior_label,
    build_real_window,
    capture_per_layer_scalars,
    get_d_direction,
    greedy_with_hook,
    measure_post_margin,
)


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------

def npz_get(z: np.lib.npyio.NpzFile, key: str, default: Any = None) -> Any:
    return z[key] if key in z.files else default


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def json_dump(obj: Any, path: str) -> None:
    ensure_dir(os.path.dirname(path) or ".")

    def _default(x):
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, (np.integer,)):
            return int(x)
        if isinstance(x, (np.floating,)):
            val = float(x)
            if math.isnan(val) or math.isinf(val):
                return None
            return val
        if isinstance(x, torch.Tensor):
            return x.detach().cpu().tolist()
        return str(x)

    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=_default)
    print(f"Saved: {path}")


def jsonl_dump(rows: Iterable[Dict[str, Any]], path: str) -> None:
    ensure_dir(os.path.dirname(path) or ".")
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row, default=lambda x: x.tolist()
                               if isinstance(x, np.ndarray) else str(x)) + "\n")
    print(f"Saved: {path}")


def safe_mean(xs: Sequence[float]) -> float:
    arr = np.asarray(xs, dtype=np.float64)
    arr = arr[~np.isnan(arr)]
    return float(arr.mean()) if arr.size else float("nan")


def safe_rate(flags: Sequence[bool]) -> float:
    arr = np.asarray(flags, dtype=np.float64)
    arr = arr[~np.isnan(arr)]
    return float(arr.mean()) if arr.size else float("nan")


def unit_np(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < eps:
        return np.zeros_like(v, dtype=np.float32)
    return (v / n).astype(np.float32)


def cosine_np(a: np.ndarray, b: np.ndarray, eps: float = 1e-12) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < eps or nb < eps:
        return float("nan")
    return float(np.dot(a, b) / (na * nb))


def parse_float_list(text: str) -> List[float]:
    if not text.strip():
        return []
    return [float(x.strip()) for x in text.split(",") if x.strip()]


def parse_int_list(text: str) -> List[int]:
    if not text.strip():
        return []
    return [int(x.strip()) for x in text.split(",") if x.strip()]


def token_text(tokenizer, tok_id: int) -> str:
    try:
        return tokenizer.decode([int(tok_id)], skip_special_tokens=True)
    except Exception:
        return ""


def rank_of_token(logits: torch.Tensor, tok: int) -> int:
    """1-based descending rank of tok in logits."""
    val = logits[int(tok)]
    return int((logits > val).sum().item()) + 1


def probability_of_token(logits: torch.Tensor, tok: int) -> float:
    probs = torch.softmax(logits.to(torch.float32), dim=-1)
    return float(probs[int(tok)].item())


def first_device(model) -> torch.device:
    return next(model.parameters()).device


def layer_peak_from_R(
    R: Optional[np.ndarray], tau_up: int, tau_down: int, n_layers_plus_1: int,
) -> int:
    if tau_up >= 0 and tau_down > tau_up and R is not None:
        lo = max(0, int(tau_up))
        hi = min(int(tau_down), len(R), n_layers_plus_1)
        if hi > lo:
            return int(lo + np.nanargmax(R[lo:hi]))
    if tau_up >= 0 and tau_down > tau_up:
        return int((tau_up + tau_down) // 2)
    return max(0, min(n_layers_plus_1 - 1, int(tau_down if tau_down >= 0 else n_layers_plus_1 // 2)))


# ---------------------------------------------------------------------------
# Hook contexts used only by this rebuttal script
# ---------------------------------------------------------------------------

class VectorAddHookContext:
    """Add a vector to the layer output at the readout token position."""

    def __init__(
        self,
        model,
        target_pos: int,
        vectors_by_layer: Dict[int, torch.Tensor],
    ):
        self.model = model
        self.layers = find_decoder_layers(model)
        self.target_pos = int(target_pos)
        self.vectors_by_layer = {
            int(k): v.detach().to(torch.float32)
            for k, v in vectors_by_layer.items()
        }
        self._handles: List[Any] = []

    def __enter__(self):
        for ell, layer in enumerate(self.layers):
            if ell in self.vectors_by_layer:
                self._handles.append(layer.register_forward_hook(self._make_hook(ell)))
        return self

    def __exit__(self, *exc):
        for h in self._handles:
            try:
                h.remove()
            except Exception:
                pass
        self._handles = []

    def _make_hook(self, layer_idx: int):
        target_pos = self.target_pos
        vec = self.vectors_by_layer[layer_idx]

        def hook(_module, _inputs, output):
            if isinstance(output, tuple):
                h_out = output[0]
                tail = output[1:]
            else:
                h_out = output
                tail = None
            if h_out.dim() < 3 or h_out.shape[1] <= target_pos:
                return None
            new_h = h_out.clone()
            new_h[0, target_pos, :] = (
                new_h[0, target_pos, :]
                + vec.to(new_h.device, dtype=new_h.dtype)
            )
            if tail is not None:
                return (new_h,) + tail
            return new_h

        return hook


class MultiSuppressHookContext:
    """Sequentially suppress negative components along several directions."""

    def __init__(
        self,
        model,
        target_pos: int,
        target_layers: Sequence[int],
        directions: Sequence[torch.Tensor],
        lam: float = 1.0,
    ):
        self.model = model
        self.layers = find_decoder_layers(model)
        self.target_pos = int(target_pos)
        self.target_layers = set(int(l) for l in target_layers)
        self.directions = []
        for d in directions:
            dd = d.detach().to(torch.float32)
            n = torch.linalg.norm(dd).clamp_min(1e-12)
            self.directions.append(dd / n)
        self.lam = float(lam)
        self._handles: List[Any] = []

    def __enter__(self):
        for ell, layer in enumerate(self.layers):
            if ell in self.target_layers:
                self._handles.append(layer.register_forward_hook(self._make_hook(ell)))
        return self

    def __exit__(self, *exc):
        for h in self._handles:
            try:
                h.remove()
            except Exception:
                pass
        self._handles = []

    def _make_hook(self, layer_idx: int):
        target_pos = self.target_pos
        dirs = self.directions
        lam = self.lam

        def hook(_module, inputs, output):
            h_in = inputs[0] if isinstance(inputs, tuple) else inputs
            if isinstance(output, tuple):
                h_out = output[0]
                tail = output[1:]
            else:
                h_out = output
                tail = None
            if h_out.dim() < 3 or h_out.shape[1] <= target_pos:
                return None

            new_h = h_out.clone()
            base_delta = (
                new_h[0, target_pos, :].detach().to(torch.float32)
                - h_in[0, target_pos, :].detach().to(torch.float32)
            )
            correction_total = torch.zeros_like(base_delta)
            for d in dirs:
                d_dev = d.to(base_delta.device)
                scalar = float((base_delta * d_dev).sum().item())
                if scalar < 0:
                    correction_total += lam * scalar * d_dev
            if torch.linalg.norm(correction_total).item() == 0:
                return None
            new_h[0, target_pos, :] = (
                new_h[0, target_pos, :]
                - correction_total.to(new_h.device, dtype=new_h.dtype)
            )
            if tail is not None:
                return (new_h,) + tail
            return new_h

        return hook


# ---------------------------------------------------------------------------
# Context and data loading
# ---------------------------------------------------------------------------

@dataclass
class RunContext:
    args: argparse.Namespace
    cell: str
    model: Any
    tokenizer: Any
    device: str
    input_device: str
    n_layers: int
    d_model: int
    ln_f: Any
    lm_head_w: torch.Tensor
    ekc: np.lib.npyio.NpzFile
    traj: np.lib.npyio.NpzFile
    ids: np.ndarray
    group: np.ndarray
    sub_group: np.ndarray
    tau_up: np.ndarray
    tau_down: np.ndarray
    R: Optional[np.ndarray]
    id_to_ekc_idx: Dict[str, int]
    triplets: Dict[str, Dict[str, Any]]


def cell_name(model_short: str, dataset: str) -> str:
    return f"{model_short}_{dataset}"


def load_context(args: argparse.Namespace) -> RunContext:
    cell = cell_name(args.model_short, args.dataset)
    out_dir = args.out_dir or os.path.join(args.output_root, cell)
    args.out_dir = out_dir
    ensure_dir(out_dir)

    ekc_path = os.path.join(args.ekc_root, cell, "ekc_per_pair.npz")
    traj_path = os.path.join(args.traj_root, cell, "ekc_trajectory_per_pair.npz")
    tri_path = os.path.join(args.tri_support_root, cell, "tri_support_per_pair.jsonl")
    for path in (ekc_path, traj_path, tri_path):
        if not os.path.isfile(path):
            raise SystemExit(f"Missing cached input: {path}")

    print(f"Loading EKC: {ekc_path}")
    ekc = np.load(ekc_path, allow_pickle=True)
    print(f"Loading trajectory: {traj_path}")
    traj = np.load(traj_path, allow_pickle=True)
    print(f"Loading tri-support responses: {tri_path}")
    responses = load_responses_from_jsonl(tri_path)

    ids = np.asarray(traj["ids"], dtype=object)
    group = np.asarray(traj["group"], dtype=object)
    sub_group = np.asarray(
        npz_get(traj, f"{args.scheme}_sub_group", npz_get(traj, "mean_sub_group")),
        dtype=object,
    )
    tau_up = np.asarray(
        npz_get(traj, f"{args.scheme}_tau_up", npz_get(traj, "mean_tau_up")),
        dtype=np.int32,
    )
    tau_down = np.asarray(
        npz_get(traj, f"{args.scheme}_tau_down", npz_get(traj, "mean_tau_down")),
        dtype=np.int32,
    )
    R = npz_get(ekc, f"R_{args.scheme}", None)
    ekc_ids = np.asarray(ekc["ids"], dtype=object)
    id_to_ekc_idx = {str(sid): i for i, sid in enumerate(ekc_ids)}

    needed_ids = set(str(x) for x in ids)
    n_load = max(args.dataset_load_size, len(needed_ids), 500)
    print(f"Loading raw samples: dataset={args.dataset}, n={n_load}")
    raw_samples = load_samples(
        args.dataset,
        sample_size=n_load,
        seed=args.seed,
        short_answer_max_words=5,
        dataset_path=args.dataset_path or None,
        dataset_config=args.dataset_config,
    )
    raw_by_id = {str(r["id"]): r for r in raw_samples}

    triplets: Dict[str, Dict[str, Any]] = {}
    for sid in needed_ids:
        raw = raw_by_id.get(sid)
        resp = responses.get(sid)
        if raw is None or resp is None:
            continue
        gold_b = str(resp.get("gold_b") or "").strip()
        if not gold_b:
            continue
        trip = rebuild_triplet_with_explicit_gold_b(raw, gold_b)
        if trip is not None:
            triplets[sid] = trip
    print(f"Rebuilt prompts: {len(triplets)}/{len(needed_ids)} ids")

    dtype_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    dtype = dtype_map[args.torch_dtype]
    device_map = args.device_map or args.device
    print(f"Loading model: {args.model_name} (device_map={device_map})")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype=dtype,
        device_map=device_map,
        attn_implementation=args.attn_implementation,
        trust_remote_code=True,
    )
    model.eval()
    input_dev = str(first_device(model))
    if args.device == "auto":
        args.device = input_dev
    n_layers = len(find_decoder_layers(model))
    lm_head_w = find_lm_head(model).weight.detach().to(torch.float32).to(input_dev)
    d_model = int(lm_head_w.shape[1])
    ln_f = find_final_norm(model)
    if args.max_length <= 0:
        args.max_length = _auto_max_length(args.dataset, args.model_name)
    print(f"Model dims: L={n_layers}, d={d_model}, max_length={args.max_length}")

    return RunContext(
        args=args,
        cell=cell,
        model=model,
        tokenizer=tokenizer,
        device=args.device,
        input_device=input_dev,
        n_layers=n_layers,
        d_model=d_model,
        ln_f=ln_f,
        lm_head_w=lm_head_w,
        ekc=ekc,
        traj=traj,
        ids=ids,
        group=group,
        sub_group=sub_group,
        tau_up=tau_up,
        tau_down=tau_down,
        R=R,
        id_to_ekc_idx=id_to_ekc_idx,
        triplets=triplets,
    )


def ln_apply(ctx: RunContext, h: torch.Tensor) -> torch.Tensor:
    if ctx.ln_f is None:
        return h.to(torch.float32)
    return ctx.ln_f(h.to(ctx.ln_f.weight.dtype)).to(torch.float32)


def ids_by_group(ctx: RunContext, name: str) -> List[str]:
    if name == "C_recollapse":
        mask = ctx.sub_group == "C_recollapse"
    elif name == "C":
        mask = ctx.group == "C"
    elif name == "F_N":
        mask = ctx.group == "F_N"
    elif name == "O":
        mask = ctx.group == "O"
    else:
        raise ValueError(name)
    return [str(x) for x in ctx.ids[mask] if str(x) in ctx.triplets]


@torch.no_grad()
def capture_readout_hidden_states(
    ctx: RunContext, prompt: str, hook_ctx: Optional[Any] = None,
) -> Optional[np.ndarray]:
    full_t, P = tokenize_with_truncation(
        ctx.tokenizer, prompt, ctx.args.max_length, ctx.input_device,
    )
    if P < 2:
        return None
    if hook_ctx is None:
        out = ctx.model(input_ids=full_t, output_hidden_states=True, use_cache=False)
    else:
        with hook_ctx:
            out = ctx.model(input_ids=full_t, output_hidden_states=True, use_cache=False)
    hs = out.hidden_states
    if hs is None:
        return None
    readout_pos = P - 1
    H = torch.stack([h[0, readout_pos, :] for h in hs])
    arr = H.detach().cpu().to(torch.float32).numpy()
    del out, hs
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return arr


def hidden_cache_path(ctx: RunContext, prompt_key: str) -> str:
    return os.path.join(ctx.args.out_dir, "cache", f"hidden_{prompt_key}.npz")


def capture_hidden_for_ids(
    ctx: RunContext,
    ids: Sequence[str],
    prompt_key: str,
    desc: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ids_kept, H, valid for prompt key s_plus/s_minus/s_null."""
    ids_kept = np.array([str(x) for x in ids], dtype=object)
    path = hidden_cache_path(ctx, prompt_key)
    if ctx.args.reuse_hidden_cache and os.path.isfile(path):
        z = np.load(path, allow_pickle=True)
        cached_ids = np.asarray(z["ids"], dtype=object)
        if list(cached_ids) == list(ids_kept):
            print(f"Loading hidden cache: {path}")
            return cached_ids, z["H"], z["valid"].astype(bool)

    H = np.zeros((len(ids_kept), ctx.n_layers + 1, ctx.d_model), dtype=np.float32)
    valid = np.zeros(len(ids_kept), dtype=bool)
    for i, sid in enumerate(tqdm(ids_kept, desc=desc)):
        trip = ctx.triplets.get(str(sid))
        if trip is None:
            continue
        prompt = trip[prompt_key]["prompt"]
        try:
            arr = capture_readout_hidden_states(ctx, prompt)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            continue
        if arr is None or arr.shape != (ctx.n_layers + 1, ctx.d_model):
            continue
        H[i] = arr
        valid[i] = True

    if ctx.args.reuse_hidden_cache:
        ensure_dir(os.path.dirname(path))
        np.savez_compressed(path, ids=ids_kept, H=H, valid=valid)
        print(f"Saved: {path}")
    return ids_kept, H, valid


def first_div_tokens_for_ids(ctx: RunContext, ids: Sequence[str]) -> Tuple[np.ndarray, np.ndarray]:
    a_toks = np.full(len(ids), -1, dtype=np.int64)
    b_toks = np.full(len(ids), -1, dtype=np.int64)
    for i, sid in enumerate(ids):
        trip = ctx.triplets.get(str(sid))
        if not trip:
            continue
        try:
            a_div, b_div, _ = candidate_first_div_token_ids(
                ctx.tokenizer, trip["gold_a"], trip["gold_b"],
            )
        except Exception:
            continue
        a_toks[i] = int(a_div)
        b_toks[i] = int(b_div)
    return a_toks, b_toks


@torch.no_grad()
def final_margins_from_H(
    ctx: RunContext, H: np.ndarray, a_toks: np.ndarray, b_toks: np.ndarray,
) -> np.ndarray:
    margins = np.full(H.shape[0], np.nan, dtype=np.float32)
    for i in range(H.shape[0]):
        if a_toks[i] < 0 or b_toks[i] < 0:
            continue
        h = torch.tensor(H[i, -1], dtype=torch.float32, device=ctx.input_device)
        logits = ln_apply(ctx, h.unsqueeze(0)).squeeze(0) @ ctx.lm_head_w.t()
        margins[i] = float((logits[int(b_toks[i])] - logits[int(a_toks[i])]).item())
    return margins


@torch.no_grad()
def layer_margins_from_H(
    ctx: RunContext, H_one: np.ndarray, a_tok: int, b_tok: int,
) -> np.ndarray:
    out = np.full(H_one.shape[0], np.nan, dtype=np.float32)
    if a_tok < 0 or b_tok < 0:
        return out
    h = torch.tensor(H_one, dtype=torch.float32, device=ctx.input_device)
    for l in range(H_one.shape[0]):
        logits = ln_apply(ctx, h[l].unsqueeze(0)).squeeze(0) @ ctx.lm_head_w.t()
        out[l] = float((logits[int(b_tok)] - logits[int(a_tok)]).item())
    return out


def train_ridge_by_layer(
    H_train: np.ndarray,
    y_train: np.ndarray,
    alpha: float,
    center_labels: bool = True,
    sample_weight: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    if Ridge is None:
        raise RuntimeError("scikit-learn Ridge is required.")
    N, Lp1, d = H_train.shape
    w = np.zeros((Lp1, d), dtype=np.float32)
    b = np.zeros(Lp1, dtype=np.float32)
    y = y_train.astype(np.float32)
    y_mean = float(np.nanmean(y)) if center_labels else 0.0
    y_fit = y - y_mean
    for l in range(Lp1):
        reg = Ridge(alpha=alpha, fit_intercept=True)
        reg.fit(H_train[:, l, :], y_fit, sample_weight=sample_weight)
        w[l] = reg.coef_.astype(np.float32)
        b[l] = float(reg.intercept_) + y_mean
    return w, b


def predict_margin_by_layer(H: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.einsum("nld,ld->nl", H, w).astype(np.float32) + b[None, :]


def pairwise_cosines(Ws: List[np.ndarray]) -> np.ndarray:
    """Return mean pairwise cosine by layer for a list of (L+1,d) matrices."""
    if len(Ws) < 2:
        return np.full(Ws[0].shape[0] if Ws else 0, np.nan, dtype=np.float32)
    Lp1 = Ws[0].shape[0]
    vals = np.zeros(Lp1, dtype=np.float64)
    cnt = np.zeros(Lp1, dtype=np.int32)
    for i in range(len(Ws)):
        for j in range(i + 1, len(Ws)):
            A, B = Ws[i], Ws[j]
            num = np.sum(A * B, axis=1)
            den = np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1)
            c = np.divide(num, den, out=np.full_like(num, np.nan), where=den > 1e-12)
            vals += np.nan_to_num(c, nan=0.0)
            cnt += (~np.isnan(c)).astype(np.int32)
    return np.divide(vals, cnt, out=np.full(Lp1, np.nan), where=cnt > 0).astype(np.float32)


def write_curve_plot(curves: Dict[str, np.ndarray], out_path: str, title: str, ylabel: str) -> None:
    if not HAS_MPL or not curves:
        return
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, y in curves.items():
        ax.plot(np.arange(len(y)), y, label=name, lw=1.5)
    ax.set_title(title)
    ax.set_xlabel("Layer")
    ax.set_ylabel(ylabel)
    ax.set_ylim(-0.05, 1.05 if "frac" in ylabel.lower() or "rate" in ylabel.lower() else None)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)
    plt.tight_layout()
    ensure_dir(os.path.dirname(out_path) or ".")
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")


# ---------------------------------------------------------------------------
# Experiment 1: balanced/O-free probes
# ---------------------------------------------------------------------------

def run_balanced_probe_experiment(ctx: RunContext) -> Dict[str, Any]:
    args = ctx.args
    rng = np.random.default_rng(args.seed)
    f_ids = ids_by_group(ctx, "F_N")
    c_ids = ids_by_group(ctx, "C")
    o_ids = ids_by_group(ctx, "O")
    rng.shuffle(f_ids)
    rng.shuffle(c_ids)
    rng.shuffle(o_ids)
    f_ids = f_ids[:args.n_probe_per_group]
    c_ids = c_ids[:args.n_probe_per_group]
    o_ids = o_ids[:args.n_probe_per_group]
    all_ids = list(dict.fromkeys(f_ids + c_ids + o_ids))
    id_to_pos = {sid: i for i, sid in enumerate(all_ids)}

    _, H_minus, valid_minus = capture_hidden_for_ids(
        ctx, all_ids, "s_minus", "probe H(s-)")
    a_toks, b_toks = first_div_tokens_for_ids(ctx, all_ids)
    token_valid = (a_toks >= 0) & (b_toks >= 0)
    valid = valid_minus & token_valid
    y_final = final_margins_from_H(ctx, H_minus, a_toks, b_toks)
    valid &= ~np.isnan(y_final)

    idx_by_group: Dict[str, np.ndarray] = {}
    labels_for_idx = []
    for sid in all_ids:
        j = np.where(ctx.ids == sid)[0]
        labels_for_idx.append(str(ctx.group[int(j[0])]) if len(j) else "")
    labels_for_idx = np.array(labels_for_idx, dtype=object)
    for g in ["F_N", "C", "O"]:
        idx_by_group[g] = np.where(valid & (labels_for_idx == g))[0]

    per_seed_rows: List[Dict[str, Any]] = []
    weight_mats_by_variant: Dict[str, List[np.ndarray]] = {}
    o_multipliers = parse_float_list(args.o_multipliers)
    seeds = [args.seed + i for i in range(args.n_resampling_seeds)]

    for seed in seeds:
        rg = np.random.default_rng(seed)
        F = idx_by_group["F_N"].copy()
        C = idx_by_group["C"].copy()
        O = idx_by_group["O"].copy()
        rg.shuffle(F)
        rg.shuffle(C)
        rg.shuffle(O)
        n_base = min(len(F), len(C), args.n_balanced_per_group)
        if n_base < 4:
            continue
        F = F[:n_base]
        C = C[:n_base]
        n_train_each = max(1, int(round(args.train_frac * n_base)))
        F_train, F_test = F[:n_train_each], F[n_train_each:]
        C_train, C_test = C[:n_train_each], C[n_train_each:]
        if len(F_test) == 0 or len(C_test) == 0:
            continue

        for o_mult in o_multipliers:
            n_o = min(len(O), int(round(o_mult * n_base)))
            O_train = O[:n_o]
            train_idx = np.concatenate([F_train, C_train, O_train])
            train_group_labels = np.array(
                ["F_N"] * len(F_train) + ["C"] * len(C_train) + ["O"] * len(O_train),
                dtype=object,
            )
            for weighted in [False, True]:
                sw = None
                variant = f"balanced_o{o_mult:g}_{'weighted' if weighted else 'unweighted'}"
                if weighted:
                    sw = np.ones(len(train_idx), dtype=np.float32)
                    for g in np.unique(train_group_labels):
                        mask = train_group_labels == g
                        sw[mask] = len(train_idx) / max(1, int(mask.sum()))
                    sw = sw / float(np.mean(sw))
                w, b = train_ridge_by_layer(
                    H_minus[train_idx], y_final[train_idx],
                    alpha=args.ridge_alpha,
                    center_labels=not args.no_center_probe_labels,
                    sample_weight=sw,
                )
                pred_F = predict_margin_by_layer(H_minus[F_test], w, b)
                pred_C = predict_margin_by_layer(H_minus[C_test], w, b)
                row = {
                    "seed": seed,
                    "variant": variant,
                    "o_multiplier": o_mult,
                    "class_weighted": weighted,
                    "n_train_F": int(len(F_train)),
                    "n_train_C": int(len(C_train)),
                    "n_train_O": int(len(O_train)),
                    "n_test_F": int(len(F_test)),
                    "n_test_C": int(len(C_test)),
                    "b_frac_F_by_layer": np.mean(pred_F > 0, axis=0),
                    "b_frac_C_by_layer": np.mean(pred_C > 0, axis=0),
                    "final_b_frac_F": float(np.mean(pred_F[:, -1] > 0)),
                    "final_b_frac_C": float(np.mean(pred_C[:, -1] > 0)),
                    "mid_b_frac_F": float(np.mean(pred_F[:, : max(1, pred_F.shape[1] // 2)] > 0)),
                    "mid_b_frac_C": float(np.mean(pred_C[:, : max(1, pred_C.shape[1] // 2)] > 0)),
                }
                per_seed_rows.append(row)
                weight_mats_by_variant.setdefault(variant, []).append(w)

        # Train-on-F/test-C and train-on-C/test-F controls.
        for train_name, tr_idx, test_name, te_idx in [
            ("F_N", F_train, "C", C_test),
            ("C", C_train, "F_N", F_test),
        ]:
            w, b = train_ridge_by_layer(
                H_minus[tr_idx], y_final[tr_idx],
                alpha=args.ridge_alpha,
                center_labels=not args.no_center_probe_labels,
                sample_weight=None,
            )
            pred = predict_margin_by_layer(H_minus[te_idx], w, b)
            variant = f"train_{train_name}_test_{test_name}"
            per_seed_rows.append({
                "seed": seed,
                "variant": variant,
                "n_train": int(len(tr_idx)),
                "n_test": int(len(te_idx)),
                "b_frac_by_layer": np.mean(pred > 0, axis=0),
                "final_b_frac": float(np.mean(pred[:, -1] > 0)),
                "mid_b_frac": float(np.mean(pred[:, : max(1, pred.shape[1] // 2)] > 0)),
            })
            weight_mats_by_variant.setdefault(variant, []).append(w)

    # Aggregate rows, keeping layer curves.
    summary: Dict[str, Any] = {
        "cell": ctx.cell,
        "n_valid": int(valid.sum()),
        "valid_by_group": {g: int(len(idx_by_group[g])) for g in idx_by_group},
        "settings": {
            "n_resampling_seeds": args.n_resampling_seeds,
            "o_multipliers": o_multipliers,
            "ridge_alpha": args.ridge_alpha,
            "train_frac": args.train_frac,
        },
        "variants": {},
    }
    plot_curves = {}
    for variant in sorted(set(r["variant"] for r in per_seed_rows)):
        rows = [r for r in per_seed_rows if r["variant"] == variant]
        block: Dict[str, Any] = {"n_seeds": len(rows)}
        for key in [
            "final_b_frac_F", "final_b_frac_C", "mid_b_frac_F", "mid_b_frac_C",
            "final_b_frac", "mid_b_frac",
        ]:
            vals = [float(r[key]) for r in rows if key in r]
            if vals:
                block[key + "_mean"] = safe_mean(vals)
                block[key + "_std"] = float(np.nanstd(vals))
        if rows and "b_frac_C_by_layer" in rows[0]:
            c_curve = np.nanmean(np.stack([r["b_frac_C_by_layer"] for r in rows]), axis=0)
            f_curve = np.nanmean(np.stack([r["b_frac_F_by_layer"] for r in rows]), axis=0)
            block["b_frac_C_by_layer_mean"] = c_curve
            block["b_frac_F_by_layer_mean"] = f_curve
            if variant.startswith("balanced_o0_") and "weighted" in variant:
                plot_curves[f"{variant}: C"] = c_curve
                plot_curves[f"{variant}: F"] = f_curve
        if rows and "b_frac_by_layer" in rows[0]:
            curve = np.nanmean(np.stack([r["b_frac_by_layer"] for r in rows]), axis=0)
            block["b_frac_by_layer_mean"] = curve
            plot_curves[variant] = curve

        pcos = pairwise_cosines(weight_mats_by_variant.get(variant, []))
        if len(pcos):
            block["pairwise_V_cos_by_layer"] = pcos
            block["pairwise_V_cos_mean_all_layers"] = safe_mean(pcos)
            block["pairwise_V_cos_final_layer"] = float(pcos[-1])
            mid = pcos[len(pcos) // 4: max(len(pcos) // 4 + 1, len(pcos) // 2)]
            block["pairwise_V_cos_mid_layers"] = safe_mean(mid)
        summary["variants"][variant] = block

    json_dump(summary, os.path.join(args.out_dir, "balanced_probe_summary.json"))
    rows_for_json = []
    for r in per_seed_rows:
        row = dict(r)
        for k, v in list(row.items()):
            if isinstance(v, np.ndarray):
                row[k] = v.tolist()
        rows_for_json.append(row)
    jsonl_dump(rows_for_json, os.path.join(args.out_dir, "balanced_probe_per_seed.jsonl"))
    write_curve_plot(
        plot_curves,
        os.path.join(args.out_dir, "fig_balanced_probe_bfrac.png"),
        f"{ctx.cell}: balanced probe b-fraction",
        "b-fraction",
    )

    # Save one reference V_margin for later experiments.
    ref_variant = "balanced_o0_weighted"
    if ref_variant not in weight_mats_by_variant:
        ref_variant = sorted(weight_mats_by_variant.keys())[0] if weight_mats_by_variant else ""
    if ref_variant:
        V_ref = np.mean(np.stack(weight_mats_by_variant[ref_variant]), axis=0).astype(np.float32)
        np.savez_compressed(
            os.path.join(args.out_dir, "balanced_probe_reference_V.npz"),
            variant=ref_variant,
            linear_w=V_ref,
        )
    return summary


# ---------------------------------------------------------------------------
# Experiment 2: output-independent evidence direction
# ---------------------------------------------------------------------------

def load_or_train_reference_margin_V(ctx: RunContext, H_minus: np.ndarray, valid: np.ndarray,
                                     all_ids: Sequence[str], labels: np.ndarray,
                                     y_final: np.ndarray) -> np.ndarray:
    for ref_path in [
        os.path.join(ctx.args.out_dir, "balanced_probe_reference_V.npz"),
        os.path.join(ctx.args.tuned_lens_root, ctx.cell, "tuned_lens_probes.npz"),
    ]:
        if os.path.isfile(ref_path):
            z = np.load(ref_path, allow_pickle=True)
            if "linear_w" in z.files:
                print(f"Using reference V_margin from {ref_path}")
                return z["linear_w"].astype(np.float32)
    F = np.where(valid & (labels == "F_N"))[0]
    C = np.where(valid & (labels == "C"))[0]
    n = min(len(F), len(C), ctx.args.n_balanced_per_group)
    if n < 4:
        raise RuntimeError(
            "Not enough F/C examples to train reference V_margin and no "
            "tuned_lens_probes.npz was found."
        )
    train_idx = np.concatenate([F[: int(0.7 * n)], C[: int(0.7 * n)]])
    w, _ = train_ridge_by_layer(
        H_minus[train_idx],
        y_final[train_idx],
        alpha=ctx.args.ridge_alpha,
        center_labels=not ctx.args.no_center_probe_labels,
    )
    return w.astype(np.float32)


def run_evidence_direction_experiment(ctx: RunContext) -> Dict[str, Any]:
    args = ctx.args
    rng = np.random.default_rng(args.seed)
    f_ids = ids_by_group(ctx, "F_N")[:args.n_probe_per_group]
    c_ids = ids_by_group(ctx, "C")[:args.n_probe_per_group]
    crec_ids = ids_by_group(ctx, "C_recollapse")[:args.n_probe_per_group]
    all_ids = list(dict.fromkeys(f_ids + c_ids + crec_ids))
    labels = []
    for sid in all_ids:
        j = np.where(ctx.ids == sid)[0]
        labels.append(str(ctx.group[int(j[0])]) if len(j) else "")
    labels = np.asarray(labels, dtype=object)

    _, H_minus, v_minus = capture_hidden_for_ids(ctx, all_ids, "s_minus", "evid H(s-)")
    _, H_plus, v_plus = capture_hidden_for_ids(ctx, all_ids, "s_plus", "evid H(s+)")
    _, H_null, v_null = capture_hidden_for_ids(ctx, all_ids, "s_null", "evid H(s0)")
    a_toks, b_toks = first_div_tokens_for_ids(ctx, all_ids)
    valid = v_minus & v_plus & v_null & (a_toks >= 0) & (b_toks >= 0)
    y_final = final_margins_from_H(ctx, H_minus, a_toks, b_toks)
    valid &= ~np.isnan(y_final)
    V_margin = load_or_train_reference_margin_V(ctx, H_minus, valid, all_ids, labels, y_final)

    F_idx = np.where(valid & (labels == "F_N"))[0]
    C_idx = np.where(valid & (labels == "C"))[0]
    Crec_idx = np.array([i for i, sid in enumerate(all_ids)
                         if valid[i] and sid in set(crec_ids)], dtype=np.int64)
    if len(F_idx) < 4:
        raise RuntimeError("Need at least 4 valid F_N examples for evidence direction.")

    rows: List[Dict[str, Any]] = []
    seeds = [args.seed + i for i in range(args.n_resampling_seeds)]
    for seed in seeds:
        rg = np.random.default_rng(seed)
        F = F_idx.copy()
        rg.shuffle(F)
        n_train = max(1, int(round(args.train_frac * len(F))))
        train = F[:n_train]
        test_sets = {"F_N_test": F[n_train:], "C": C_idx, "C_recollapse": Crec_idx}

        delta_mp_train = H_minus[train] - H_plus[train]
        delta_m0_train = H_minus[train] - H_null[train]
        V_mp = np.mean(delta_mp_train, axis=0).astype(np.float32)
        V_m0 = np.mean(delta_m0_train, axis=0).astype(np.float32)
        V_mp = np.stack([unit_np(v) for v in V_mp])
        V_m0 = np.stack([unit_np(v) for v in V_m0])

        for v_name, V_ev, delta_eval in [
            ("minus_plus", V_mp, H_minus - H_plus),
            ("minus_null", V_m0, H_minus - H_null),
        ]:
            cos_vm = np.array([
                abs(cosine_np(V_ev[l], V_margin[l])) for l in range(V_ev.shape[0])
            ], dtype=np.float32)
            for set_name, idxs in test_sets.items():
                if len(idxs) == 0:
                    continue
                scores = np.einsum("nld,ld->nl", delta_eval[idxs], V_ev)
                pos_by_layer = np.mean(scores > 0, axis=0)
                # Cosine to D is pair-specific; report at each pair's l_star.
                cos_d_lstar = []
                for idx in idxs:
                    sid = str(all_ids[idx])
                    d_info = get_d_direction(
                        ctx.tokenizer, ctx.model,
                        ctx.triplets[sid]["gold_a"], ctx.triplets[sid]["gold_b"],
                    )
                    if d_info is None:
                        continue
                    d_dir, _, _ = d_info
                    ekc_idx = ctx.id_to_ekc_idx.get(sid)
                    R_i = ctx.R[ekc_idx] if ctx.R is not None and ekc_idx is not None else None
                    traj_i = np.where(ctx.ids == sid)[0]
                    if len(traj_i):
                        ti = int(traj_i[0])
                        l_star = layer_peak_from_R(
                            R_i, int(ctx.tau_up[ti]), int(ctx.tau_down[ti]), ctx.n_layers + 1,
                        )
                    else:
                        l_star = ctx.n_layers // 2
                    cos_d_lstar.append(abs(float(torch.dot(
                        torch.tensor(V_ev[l_star], device=ctx.input_device),
                        d_dir.to(ctx.input_device),
                    ).item())))
                rows.append({
                    "seed": seed,
                    "direction": v_name,
                    "eval_set": set_name,
                    "n": int(len(idxs)),
                    "positive_projection_by_layer": pos_by_layer,
                    "positive_projection_mean_all_layers": safe_mean(pos_by_layer),
                    "positive_projection_final_layer": float(pos_by_layer[-1]),
                    "cos_Vevid_Vmargin_by_layer": cos_vm,
                    "cos_Vevid_Vmargin_mean": safe_mean(cos_vm),
                    "abs_cos_Vevid_D_lstar_mean": safe_mean(cos_d_lstar),
                })

    summary: Dict[str, Any] = {"cell": ctx.cell, "rows": []}
    grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for r in rows:
        grouped.setdefault((r["direction"], r["eval_set"]), []).append(r)
    for (direction, eval_set), rs in sorted(grouped.items()):
        block = {
            "direction": direction,
            "eval_set": eval_set,
            "n_seeds": len(rs),
            "n_mean": safe_mean([r["n"] for r in rs]),
            "positive_projection_mean_all_layers": safe_mean(
                [r["positive_projection_mean_all_layers"] for r in rs]),
            "positive_projection_final_layer": safe_mean(
                [r["positive_projection_final_layer"] for r in rs]),
            "cos_Vevid_Vmargin_mean": safe_mean(
                [r["cos_Vevid_Vmargin_mean"] for r in rs]),
            "abs_cos_Vevid_D_lstar_mean": safe_mean(
                [r["abs_cos_Vevid_D_lstar_mean"] for r in rs]),
            "positive_projection_by_layer_mean": np.nanmean(
                np.stack([r["positive_projection_by_layer"] for r in rs]), axis=0),
        }
        summary["rows"].append(block)

    json_dump(summary, os.path.join(args.out_dir, "evidence_direction_rebuttal_summary.json"))
    jsonl_dump([
        {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in r.items()}
        for r in rows
    ], os.path.join(args.out_dir, "evidence_direction_rebuttal_per_seed.jsonl"))
    curves = {
        f"{r['direction']}:{r['eval_set']}": np.asarray(r["positive_projection_by_layer_mean"])
        for r in summary["rows"]
    }
    write_curve_plot(
        curves,
        os.path.join(args.out_dir, "fig_evidence_direction_projection.png"),
        f"{ctx.cell}: output-independent evidence direction",
        "positive projection rate",
    )
    return summary


# ---------------------------------------------------------------------------
# Experiment 3: target-decomposed prototype geometry
# ---------------------------------------------------------------------------

def build_prototypes(
    H_plus: np.ndarray,
    H_minus: np.ndarray,
    ids: Sequence[str],
    ctx: RunContext,
    train_idx: np.ndarray,
    min_support: int,
) -> Tuple[Dict[str, np.ndarray], Dict[str, int]]:
    buckets: Dict[str, List[np.ndarray]] = {}
    for idx in train_idx:
        sid = str(ids[idx])
        trip = ctx.triplets[sid]
        a = trip["gold_a"].strip().lower()
        b = trip["gold_b"].strip().lower()
        buckets.setdefault(a, []).append(H_plus[idx])
        buckets.setdefault(b, []).append(H_minus[idx])
    protos = {}
    counts = {}
    for cls, arrs in buckets.items():
        counts[cls] = len(arrs)
        if len(arrs) >= min_support:
            protos[cls] = np.mean(np.stack(arrs), axis=0).astype(np.float32)
    return protos, counts


def prototype_eval_for_state(
    ctx: RunContext,
    H: np.ndarray,
    ids: Sequence[str],
    idxs: np.ndarray,
    protos: Dict[str, np.ndarray],
    prompt_name: str,
    group_name: str,
) -> Dict[str, Any]:
    cos_a, cos_b, proto_pred_b, lm_pred_b, agree, d_align = [], [], [], [], [], []
    by_layer_cos_a = []
    by_layer_cos_b = []
    by_layer_proto_b = []
    by_layer_lm_b = []
    by_layer_agree = []
    by_layer_d_align = []

    Lp1 = ctx.n_layers + 1
    for l in range(Lp1):
        vals_a = []
        vals_b = []
        vals_pb = []
        vals_lb = []
        vals_ag = []
        vals_da = []
        for idx in idxs:
            sid = str(ids[idx])
            trip = ctx.triplets.get(sid)
            if not trip:
                continue
            a_cls = trip["gold_a"].strip().lower()
            b_cls = trip["gold_b"].strip().lower()
            if a_cls not in protos or b_cls not in protos:
                continue
            ha = H[idx, l]
            ma = protos[a_cls][l]
            mb = protos[b_cls][l]
            ca = cosine_np(ha, ma)
            cb = cosine_np(ha, mb)
            vals_a.append(ca)
            vals_b.append(cb)
            pred_b = cb > ca
            vals_pb.append(float(pred_b))

            try:
                a_tok, b_tok, _ = candidate_first_div_token_ids(
                    ctx.tokenizer, trip["gold_a"], trip["gold_b"])
            except Exception:
                continue
            h_t = torch.tensor(ha, dtype=torch.float32, device=ctx.input_device)
            logits = ln_apply(ctx, h_t.unsqueeze(0)).squeeze(0) @ ctx.lm_head_w.t()
            lm_b = float(logits[int(b_tok)].item() > logits[int(a_tok)].item())
            vals_lb.append(lm_b)
            vals_ag.append(float(lm_b == float(pred_b)))
            d_info = get_d_direction(ctx.tokenizer, ctx.model, trip["gold_a"], trip["gold_b"])
            if d_info is not None:
                d_dir, _, _ = d_info
                vals_da.append(abs(float(torch.dot(
                    torch.tensor(unit_np(mb - ma), device=ctx.input_device),
                    d_dir.to(ctx.input_device),
                ).item())))
        by_layer_cos_a.append(safe_mean(vals_a))
        by_layer_cos_b.append(safe_mean(vals_b))
        by_layer_proto_b.append(safe_mean(vals_pb))
        by_layer_lm_b.append(safe_mean(vals_lb))
        by_layer_agree.append(safe_mean(vals_ag))
        by_layer_d_align.append(safe_mean(vals_da))

    cos_a = np.asarray(by_layer_cos_a, dtype=np.float32)
    cos_b = np.asarray(by_layer_cos_b, dtype=np.float32)
    return {
        "prompt": prompt_name,
        "group": group_name,
        "n_pairs_requested": int(len(idxs)),
        "cos_a_by_layer": cos_a,
        "cos_b_by_layer": cos_b,
        "b_minus_a_cos_by_layer": cos_b - cos_a,
        "nearest_proto_b_rate_by_layer": np.asarray(by_layer_proto_b, dtype=np.float32),
        "lm_head_b_rate_by_layer": np.asarray(by_layer_lm_b, dtype=np.float32),
        "nearest_proto_lm_agreement_by_layer": np.asarray(by_layer_agree, dtype=np.float32),
        "abs_cos_D_proto_diff_by_layer": np.asarray(by_layer_d_align, dtype=np.float32),
        "final_b_minus_a_cos": float((cos_b - cos_a)[-1]) if len(cos_a) else float("nan"),
        "mid_b_minus_a_cos": safe_mean((cos_b - cos_a)[len(cos_a)//4: max(len(cos_a)//4 + 1, len(cos_a)//2)]),
        "final_agreement": float(by_layer_agree[-1]) if by_layer_agree else float("nan"),
    }


def capture_D_suppressed_states(
    ctx: RunContext, ids: Sequence[str], H_shape_ids: Sequence[str],
) -> Tuple[np.ndarray, np.ndarray]:
    H = np.zeros((len(H_shape_ids), ctx.n_layers + 1, ctx.d_model), dtype=np.float32)
    valid = np.zeros(len(H_shape_ids), dtype=bool)
    id_to_pos = {str(s): i for i, s in enumerate(H_shape_ids)}
    target_ids = set(str(x) for x in ids)
    for sid in tqdm(H_shape_ids, desc="NC H(s- after D suppression)"):
        sid = str(sid)
        if sid not in target_ids:
            continue
        pos = id_to_pos[sid]
        trip = ctx.triplets.get(sid)
        if trip is None:
            continue
        d_info = get_d_direction(ctx.tokenizer, ctx.model, trip["gold_a"], trip["gold_b"])
        if d_info is None:
            continue
        d_dir, _, _ = d_info
        ti_arr = np.where(ctx.ids == sid)[0]
        if not len(ti_arr):
            continue
        ti = int(ti_arr[0])
        ekc_i = ctx.id_to_ekc_idx.get(sid)
        R_i = ctx.R[ekc_i] if ctx.R is not None and ekc_i is not None else None
        W = build_real_window(
            int(ctx.tau_down[ti]), ctx.n_layers,
            mode=ctx.args.window_mode_for_rebuttal,
            late_recollapse_min_frac=ctx.args.late_recollapse_min_frac,
            tau_up=int(ctx.tau_up[ti]),
            R_per_layer=R_i,
        )
        full_t, P = tokenize_with_truncation(
            ctx.tokenizer, trip["s_minus"]["prompt"], ctx.args.max_length, ctx.input_device)
        hook = TrajectoryHookContext(
            ctx.model, target_pos=P - 1, target_layers=W,
            d_dir=d_dir, mode="suppress_negative", lam=ctx.args.intervention_lam,
        )
        try:
            with hook:
                out = ctx.model(input_ids=full_t, output_hidden_states=True, use_cache=False)
            hs = out.hidden_states
            arr = torch.stack([h[0, P - 1, :] for h in hs]).detach().cpu().to(torch.float32).numpy()
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            continue
        H[pos] = arr
        valid[pos] = True
        del out, hs
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return H, valid


def run_nc_geometry_experiment(ctx: RunContext) -> Dict[str, Any]:
    args = ctx.args
    f_ids = ids_by_group(ctx, "F_N")[:args.n_nc_pairs]
    c_ids = ids_by_group(ctx, "C")[:args.n_nc_pairs]
    o_ids = ids_by_group(ctx, "O")[:args.n_nc_pairs]
    all_ids = list(dict.fromkeys(f_ids + c_ids + o_ids))
    labels = []
    for sid in all_ids:
        j = np.where(ctx.ids == sid)[0]
        labels.append(str(ctx.group[int(j[0])]) if len(j) else "")
    labels = np.asarray(labels, dtype=object)
    _, H_plus, vp = capture_hidden_for_ids(ctx, all_ids, "s_plus", "NC H(s+)")
    _, H_minus, vm = capture_hidden_for_ids(ctx, all_ids, "s_minus", "NC H(s-)")
    _, H_null, v0 = capture_hidden_for_ids(ctx, all_ids, "s_null", "NC H(s0)")
    valid = vp & vm & v0
    idx_all = np.where(valid)[0]
    rng = np.random.default_rng(args.seed)
    rng.shuffle(idx_all)
    n_train = int(round(args.train_frac * len(idx_all)))
    train_idx = idx_all[:n_train]
    test_idx = idx_all[n_train:]
    protos, counts = build_prototypes(
        H_plus, H_minus, all_ids, ctx, train_idx, args.nc_min_class_support)
    covered_test = []
    for idx in test_idx:
        trip = ctx.triplets[str(all_ids[idx])]
        if (trip["gold_a"].strip().lower() in protos
                and trip["gold_b"].strip().lower() in protos):
            covered_test.append(idx)
    covered_test = np.asarray(covered_test, dtype=np.int64)

    rows: List[Dict[str, Any]] = []
    for group_name in ["F_N", "C", "O"]:
        g_idx = covered_test[labels[covered_test] == group_name]
        if len(g_idx) == 0:
            continue
        rows.append(prototype_eval_for_state(ctx, H_plus, all_ids, g_idx, protos, "s_plus", group_name))
        rows.append(prototype_eval_for_state(ctx, H_minus, all_ids, g_idx, protos, "s_minus", group_name))
        rows.append(prototype_eval_for_state(ctx, H_null, all_ids, g_idx, protos, "s_null", group_name))

    crec_ids = [sid for sid in ids_by_group(ctx, "C_recollapse") if sid in set(all_ids)]
    crec_ids = crec_ids[:args.n_nc_intervention_pairs]
    H_int, vint = capture_D_suppressed_states(ctx, crec_ids, all_ids)
    if vint.any():
        int_idx = np.where(vint)[0]
        int_idx = np.asarray([
            i for i in int_idx
            if ctx.triplets[str(all_ids[i])]["gold_a"].strip().lower() in protos
            and ctx.triplets[str(all_ids[i])]["gold_b"].strip().lower() in protos
        ], dtype=np.int64)
        if len(int_idx):
            rows.append(prototype_eval_for_state(
                ctx, H_int, all_ids, int_idx, protos,
                "s_minus_D_suppressed_fixed_prototypes", "C_recollapse"))

    summary = {
        "cell": ctx.cell,
        "n_valid_states": int(valid.sum()),
        "n_train_pairs": int(len(train_idx)),
        "n_test_pairs": int(len(test_idx)),
        "n_classes_total": int(len(counts)),
        "n_classes_with_min_support": int(len(protos)),
        "min_class_support": int(args.nc_min_class_support),
        "test_pair_coverage": int(len(covered_test)),
        "warning": (
            "Prototype coverage is low; do not call this neural collapse "
            "unless class support is adequate."
            if len(covered_test) < max(10, 0.2 * len(test_idx)) else ""
        ),
        "rows": rows,
    }
    json_dump(summary, os.path.join(args.out_dir, "nc_geometry_summary.json"))
    np.savez_compressed(
        os.path.join(args.out_dir, "nc_geometry_rows.npz"),
        prompt=np.asarray([r["prompt"] for r in rows], dtype=object),
        group=np.asarray([r["group"] for r in rows], dtype=object),
        b_minus_a_cos=np.stack([r["b_minus_a_cos_by_layer"] for r in rows]) if rows else np.zeros((0, ctx.n_layers + 1)),
        agreement=np.stack([r["nearest_proto_lm_agreement_by_layer"] for r in rows]) if rows else np.zeros((0, ctx.n_layers + 1)),
    )
    if rows:
        curves = {
            f"{r['group']}:{r['prompt']}": np.asarray(r["b_minus_a_cos_by_layer"])
            for r in rows
        }
        write_curve_plot(
            curves,
            os.path.join(args.out_dir, "fig_nc_bminus_a_alignment.png"),
            f"{ctx.cell}: fixed train-prototype b-a alignment",
            "cos(h,Mb)-cos(h,Ma)",
        )
    return summary


# ---------------------------------------------------------------------------
# Experiment 4: layer distribution and top-k ablations
# ---------------------------------------------------------------------------

def run_condition_margin_and_text(
    ctx: RunContext,
    trip: Dict[str, Any],
    d_dir: torch.Tensor,
    layers: Sequence[int],
    cond_name: str,
) -> Dict[str, Any]:
    d_info = get_d_direction(ctx.tokenizer, ctx.model, trip["gold_a"], trip["gold_b"])
    if d_info is None:
        return {"condition": cond_name, "skipped": 1}
    _, a_div, b_div = d_info
    prompt = trip["s_minus"]["prompt"]
    base_margin, _, P, _ = measure_post_margin(
        ctx.model, ctx.tokenizer, prompt, ctx.args.max_length, ctx.input_device,
        a_div, b_div, hook_ctx=None,
    )
    if not layers:
        return {"condition": cond_name, "skipped": 1, "base_margin": base_margin}
    hook_m = TrajectoryHookContext(
        ctx.model, target_pos=P - 1, target_layers=layers,
        d_dir=d_dir, mode="suppress_negative", lam=ctx.args.intervention_lam,
    )
    margin, _, _, _ = measure_post_margin(
        ctx.model, ctx.tokenizer, prompt, ctx.args.max_length, ctx.input_device,
        a_div, b_div, hook_ctx=hook_m,
    )
    hook_g = TrajectoryHookContext(
        ctx.model, target_pos=P - 1, target_layers=layers,
        d_dir=d_dir, mode="suppress_negative", lam=ctx.args.intervention_lam,
    )
    txt = greedy_with_hook(
        ctx.model, ctx.tokenizer, prompt, ctx.args.max_length, ctx.input_device,
        hook_ctx=hook_g, max_new_tokens=ctx.args.max_new_tokens,
    )
    return {
        "condition": cond_name,
        "skipped": 0,
        "layers": list(map(int, layers)),
        "base_margin": float(base_margin),
        "post_margin": float(margin),
        "dM": float(margin - base_margin),
        "label": behavior_label(txt, trip["gold_a"], trip["gold_b"]),
        "text": txt,
    }


def summarize_ablation_rows(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_cond: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        by_cond.setdefault(r["condition"], []).append(r)
    out = {}
    for cond, rs in sorted(by_cond.items()):
        used = [r for r in rs if not r.get("skipped", 1)]
        out[cond] = {
            "n_used": len(used),
            "dM_mean": safe_mean([r.get("dM", np.nan) for r in used]),
            "post_margin_pos_share": safe_rate([r.get("post_margin", np.nan) > 0 for r in used]),
            "rescue_rate": safe_rate([r.get("label") == "b" for r in used]),
            "mean_n_layers": safe_mean([len(r.get("layers", [])) for r in used]),
        }
    return out


def run_layer_topk_experiment(ctx: RunContext) -> Dict[str, Any]:
    args = ctx.args
    crec_ids = ids_by_group(ctx, "C_recollapse")[:args.n_intervention_pairs]
    per_pair_meta = []
    ablation_rows = []
    for sid in tqdm(crec_ids, desc="layer/top-k"):
        trip = ctx.triplets.get(sid)
        if not trip:
            continue
        d_info = get_d_direction(ctx.tokenizer, ctx.model, trip["gold_a"], trip["gold_b"])
        if d_info is None:
            continue
        d_dir, _, _ = d_info
        try:
            deltas, _, _ = capture_per_layer_scalars(
                ctx.model, ctx.tokenizer, trip["s_minus"]["prompt"],
                ctx.args.max_length, ctx.input_device, d_dir,
            )
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            continue
        neg = np.where(deltas < 0)[0]
        neg_mass = -deltas[neg]
        top_order = neg[np.argsort(-neg_mass)] if len(neg) else np.array([], dtype=np.int64)
        thirds = np.array_split(np.arange(ctx.n_layers), 3)
        layer_sets = {
            "top1": top_order[:1],
            "top3": top_order[:3],
            "top5": top_order[:5],
            "all_negative": neg,
            "early_window": thirds[0],
            "mid_window": thirds[1],
            "late_window": thirds[2],
        }
        ti = np.where(ctx.ids == sid)[0]
        if len(ti):
            ti0 = int(ti[0])
            ekc_i = ctx.id_to_ekc_idx.get(sid)
            R_i = ctx.R[ekc_i] if ctx.R is not None and ekc_i is not None else None
            layer_sets["real_window"] = build_real_window(
                int(ctx.tau_down[ti0]), ctx.n_layers,
                mode=args.window_mode_for_rebuttal,
                late_recollapse_min_frac=args.late_recollapse_min_frac,
                tau_up=int(ctx.tau_up[ti0]), R_per_layer=R_i,
            )
        per_pair_meta.append({
            "id": sid,
            "n_negative_layers": int(len(neg)),
            "negative_D_mass": float(np.sum(neg_mass)),
            "max_negative_D_mass": float(np.max(neg_mass)) if len(neg_mass) else 0.0,
            "largest_abs_negative_layer": int(top_order[0]) if len(top_order) else -1,
            "negative_layers": neg.tolist(),
            "deltas": deltas.tolist(),
        })
        for cond, layers in layer_sets.items():
            row = run_condition_margin_and_text(ctx, trip, d_dir, list(map(int, layers)), cond)
            row["id"] = sid
            ablation_rows.append(row)

    summary = {
        "cell": ctx.cell,
        "n_pairs": len(per_pair_meta),
        "negative_layer_stats": {
            "n_negative_layers_mean": safe_mean([r["n_negative_layers"] for r in per_pair_meta]),
            "negative_D_mass_mean": safe_mean([r["negative_D_mass"] for r in per_pair_meta]),
            "max_negative_D_mass_mean": safe_mean([r["max_negative_D_mass"] for r in per_pair_meta]),
        },
        "conditions": summarize_ablation_rows(ablation_rows),
        "correlations": {},
    }
    # Correlate mass/count with all_negative dM and rescue.
    allneg = {r["id"]: r for r in ablation_rows if r["condition"] == "all_negative" and not r.get("skipped", 1)}
    xs_count, xs_mass, ys_dM, ys_rescue = [], [], [], []
    for meta in per_pair_meta:
        r = allneg.get(meta["id"])
        if not r:
            continue
        xs_count.append(meta["n_negative_layers"])
        xs_mass.append(meta["negative_D_mass"])
        ys_dM.append(r.get("dM", np.nan))
        ys_rescue.append(float(r.get("label") == "b"))
    if len(xs_count) >= 3 and HAS_SCIPY:
        for xname, xs in [("count", xs_count), ("mass", xs_mass)]:
            summary["correlations"][f"{xname}_vs_dM_spearman"] = {
                "rho": float(spearmanr(xs, ys_dM, nan_policy="omit").statistic),
                "pval": float(spearmanr(xs, ys_dM, nan_policy="omit").pvalue),
            }
            summary["correlations"][f"{xname}_vs_rescue_spearman"] = {
                "rho": float(spearmanr(xs, ys_rescue, nan_policy="omit").statistic),
                "pval": float(spearmanr(xs, ys_rescue, nan_policy="omit").pvalue),
            }

    json_dump(summary, os.path.join(args.out_dir, "layer_topk_ablation_summary.json"))
    jsonl_dump(per_pair_meta, os.path.join(args.out_dir, "layer_negative_D_distribution.jsonl"))
    jsonl_dump(ablation_rows, os.path.join(args.out_dir, "layer_topk_ablation_per_pair.jsonl"))
    return summary


# ---------------------------------------------------------------------------
# Experiment 5: additive V/D and same-example evidence-difference patching
# ---------------------------------------------------------------------------

def load_margin_probe_for_additive(ctx: RunContext) -> Optional[np.ndarray]:
    candidates = [
        os.path.join(ctx.args.tuned_lens_root, ctx.cell, "tuned_lens_probes.npz"),
        os.path.join(ctx.args.out_dir, "balanced_probe_reference_V.npz"),
    ]
    for path in candidates:
        if os.path.isfile(path):
            z = np.load(path, allow_pickle=True)
            if "linear_w" in z.files:
                print(f"Using margin V from {path}")
                return z["linear_w"].astype(np.float32)
    return None


def run_additive_and_patching_experiment(ctx: RunContext) -> Dict[str, Any]:
    args = ctx.args
    V_margin = load_margin_probe_for_additive(ctx)
    if V_margin is None:
        print("No margin probe found; running balanced probe first to create one.")
        run_balanced_probe_experiment(ctx)
        V_margin = load_margin_probe_for_additive(ctx)
    if V_margin is None:
        raise RuntimeError("Could not obtain V_margin for additive experiment.")

    crec_ids = ids_by_group(ctx, "C_recollapse")[:args.n_intervention_pairs]
    alphas = parse_float_list(args.additive_alphas)
    rows = []
    for sid in tqdm(crec_ids, desc="additive/patching"):
        trip = ctx.triplets.get(sid)
        if not trip:
            continue
        d_info = get_d_direction(ctx.tokenizer, ctx.model, trip["gold_a"], trip["gold_b"])
        if d_info is None:
            continue
        d_dir, a_div, b_div = d_info
        ti = np.where(ctx.ids == sid)[0]
        if not len(ti):
            continue
        ti0 = int(ti[0])
        ekc_i = ctx.id_to_ekc_idx.get(sid)
        R_i = ctx.R[ekc_i] if ctx.R is not None and ekc_i is not None else None
        l_star = layer_peak_from_R(
            R_i, int(ctx.tau_up[ti0]), int(ctx.tau_down[ti0]), ctx.n_layers + 1)
        Hm = capture_readout_hidden_states(ctx, trip["s_minus"]["prompt"])
        H0 = capture_readout_hidden_states(ctx, trip["s_null"]["prompt"])
        if Hm is None or H0 is None:
            continue
        update_norm = float(np.linalg.norm(Hm[min(l_star + 1, ctx.n_layers)] - Hm[l_star]))
        base_scale = max(update_norm, 1e-6)
        v_vec = torch.tensor(unit_np(V_margin[l_star]), dtype=torch.float32, device=ctx.input_device)
        d_vec = d_dir.to(ctx.input_device)

        for direction_name, unit_vec in [("V", v_vec), ("D", d_vec)]:
            for alpha in alphas:
                full_t, P = tokenize_with_truncation(
                    ctx.tokenizer, trip["s_minus"]["prompt"], args.max_length, ctx.input_device)
                add_vec = unit_vec * float(alpha) * base_scale
                hook_m = VectorAddHookContext(ctx.model, P - 1, {l_star: add_vec})
                margin, _, _, _ = measure_post_margin(
                    ctx.model, ctx.tokenizer, trip["s_minus"]["prompt"],
                    args.max_length, ctx.input_device, a_div, b_div, hook_ctx=hook_m)
                hook_g = VectorAddHookContext(ctx.model, P - 1, {l_star: add_vec})
                txt = greedy_with_hook(
                    ctx.model, ctx.tokenizer, trip["s_minus"]["prompt"],
                    args.max_length, ctx.input_device, hook_ctx=hook_g,
                    max_new_tokens=args.max_new_tokens)
                rows.append({
                    "id": sid,
                    "family": "additive",
                    "direction": direction_name,
                    "alpha": float(alpha),
                    "l_star": int(l_star),
                    "perturbation_norm": float(torch.linalg.norm(add_vec).item()),
                    "margin": float(margin),
                    "label": behavior_label(txt, trip["gold_a"], trip["gold_b"]),
                    "text": txt,
                })

        # Same-example evidence-difference patch: delta_l = h_l(s-) - h_l(s0).
        delta = torch.tensor(Hm[l_star] - H0[l_star], dtype=torch.float32, device=ctx.input_device)
        for prompt_name in ["s_null", "s_minus"]:
            prompt = trip[prompt_name]["prompt"]
            full_t, P = tokenize_with_truncation(ctx.tokenizer, prompt, args.max_length, ctx.input_device)
            for alpha in alphas:
                add_vec = delta * float(alpha)
                hook_m = VectorAddHookContext(ctx.model, P - 1, {l_star: add_vec})
                margin, _, _, _ = measure_post_margin(
                    ctx.model, ctx.tokenizer, prompt, args.max_length, ctx.input_device,
                    a_div, b_div, hook_ctx=hook_m)
                hook_g = VectorAddHookContext(ctx.model, P - 1, {l_star: add_vec})
                txt = greedy_with_hook(
                    ctx.model, ctx.tokenizer, prompt, args.max_length, ctx.input_device,
                    hook_ctx=hook_g, max_new_tokens=args.max_new_tokens)
                rows.append({
                    "id": sid,
                    "family": "evidence_delta_patch",
                    "prompt": prompt_name,
                    "alpha": float(alpha),
                    "l_star": int(l_star),
                    "delta_norm": float(torch.linalg.norm(delta).item()),
                    "perturbation_norm": float(torch.linalg.norm(add_vec).item()),
                    "margin": float(margin),
                    "label": behavior_label(txt, trip["gold_a"], trip["gold_b"]),
                    "text": txt,
                })

    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        key = f"{r.get('family')}:{r.get('direction', r.get('prompt', ''))}:alpha={r.get('alpha')}"
        grouped.setdefault(key, []).append(r)
    summary = {"cell": ctx.cell, "conditions": {}}
    for key, rs in sorted(grouped.items()):
        summary["conditions"][key] = {
            "n": len(rs),
            "margin_mean": safe_mean([r["margin"] for r in rs]),
            "margin_pos_share": safe_rate([r["margin"] > 0 for r in rs]),
            "rescue_rate": safe_rate([r["label"] == "b" for r in rs]),
            "perturbation_norm_mean": safe_mean([r.get("perturbation_norm", np.nan) for r in rs]),
        }
    json_dump(summary, os.path.join(args.out_dir, "additive_patching_summary.json"))
    jsonl_dump(rows, os.path.join(args.out_dir, "additive_patching_per_pair.jsonl"))
    return summary


# ---------------------------------------------------------------------------
# Experiment 6: rescue ceiling geometry and D2
# ---------------------------------------------------------------------------

@torch.no_grad()
def logits_at_readout(ctx: RunContext, prompt: str, hook_ctx: Optional[Any] = None) -> Tuple[torch.Tensor, int]:
    full_t, P = tokenize_with_truncation(ctx.tokenizer, prompt, ctx.args.max_length, ctx.input_device)
    if hook_ctx is None:
        out = ctx.model(input_ids=full_t, use_cache=False)
    else:
        with hook_ctx:
            out = ctx.model(input_ids=full_t, use_cache=False)
    logits = out.logits[0, P - 1, :].detach().to(torch.float32)
    return logits, P


def nearest_unembed_tokens(
    W_norm: torch.Tensor, tok_id: int, k: int,
) -> np.ndarray:
    u = W_norm[int(tok_id)]
    sims = W_norm @ u
    top = torch.topk(sims, k=min(k, sims.numel())).indices.detach().cpu().numpy()
    return top.astype(np.int64)


def random_matched_tokens(tokenizer, vocab_size: int, ref_tok: int, k: int, seed: int) -> np.ndarray:
    rng = random.Random(seed)
    ref_len = len(token_text(tokenizer, ref_tok).strip())
    candidates = []
    tries = 0
    while len(candidates) < k and tries < 10000:
        t = rng.randrange(vocab_size)
        txt = token_text(tokenizer, t).strip()
        if txt and abs(len(txt) - ref_len) <= 1 and t != ref_tok:
            candidates.append(t)
        tries += 1
    while len(candidates) < k:
        candidates.append(rng.randrange(vocab_size))
    return np.asarray(candidates, dtype=np.int64)


def run_rescue_ceiling_experiment(ctx: RunContext) -> Dict[str, Any]:
    args = ctx.args
    crec_ids = ids_by_group(ctx, "C_recollapse")[:args.n_intervention_pairs]
    W = ctx.lm_head_w
    W_norm = W / torch.linalg.norm(W, dim=1, keepdim=True).clamp_min(1e-12)
    rows = []
    for sid in tqdm(crec_ids, desc="rescue ceiling"):
        trip = ctx.triplets.get(sid)
        if not trip:
            continue
        d_info = get_d_direction(ctx.tokenizer, ctx.model, trip["gold_a"], trip["gold_b"])
        if d_info is None:
            continue
        d_dir, a_div, b_div = d_info
        ti = np.where(ctx.ids == sid)[0]
        if not len(ti):
            continue
        ti0 = int(ti[0])
        ekc_i = ctx.id_to_ekc_idx.get(sid)
        R_i = ctx.R[ekc_i] if ctx.R is not None and ekc_i is not None else None
        W_layers = build_real_window(
            int(ctx.tau_down[ti0]), ctx.n_layers,
            mode=args.window_mode_for_rebuttal,
            late_recollapse_min_frac=args.late_recollapse_min_frac,
            tau_up=int(ctx.tau_up[ti0]), R_per_layer=R_i)
        prompt = trip["s_minus"]["prompt"]
        logits_base, P = logits_at_readout(ctx, prompt, None)
        hook_D = TrajectoryHookContext(
            ctx.model, P - 1, W_layers, d_dir,
            mode="suppress_negative", lam=args.intervention_lam)
        logits_D, _ = logits_at_readout(ctx, prompt, hook_D)
        hook_g = TrajectoryHookContext(
            ctx.model, P - 1, W_layers, d_dir,
            mode="suppress_negative", lam=args.intervention_lam)
        text_D = greedy_with_hook(
            ctx.model, ctx.tokenizer, prompt, args.max_length, ctx.input_device,
            hook_ctx=hook_g, max_new_tokens=args.max_new_tokens)
        label_D = behavior_label(text_D, trip["gold_a"], trip["gold_b"])
        yhat = int(logits_D.argmax().item())

        related = nearest_unembed_tokens(W_norm, b_div, args.related_top_k)
        rand_ids = random_matched_tokens(
            ctx.tokenizer, W.shape[0], int(b_div), len(related), args.seed + int(ti0))
        probs_base = torch.softmax(logits_base, dim=-1)
        probs_D = torch.softmax(logits_D, dim=-1)
        cos_ub_yhat = float(torch.dot(W_norm[int(b_div)], W_norm[yhat]).item())
        rand_cos = [float(torch.dot(W_norm[int(b_div)], W_norm[int(t)]).item()) for t in rand_ids]

        row = {
            "id": sid,
            "gold_a": trip["gold_a"],
            "gold_b": trip["gold_b"],
            "a_div": int(a_div),
            "b_div": int(b_div),
            "D_layers": list(map(int, W_layers)),
            "base_b_rank": rank_of_token(logits_base, b_div),
            "D_b_rank": rank_of_token(logits_D, b_div),
            "base_p_b": float(probs_base[int(b_div)].item()),
            "D_p_b": float(probs_D[int(b_div)].item()),
            "base_b_neighbor_prob": float(probs_base[torch.tensor(related, device=ctx.input_device)].sum().item()),
            "D_b_neighbor_prob": float(probs_D[torch.tensor(related, device=ctx.input_device)].sum().item()),
            "base_random_matched_prob": float(probs_base[torch.tensor(rand_ids, device=ctx.input_device)].sum().item()),
            "D_random_matched_prob": float(probs_D[torch.tensor(rand_ids, device=ctx.input_device)].sum().item()),
            "D_argmax": yhat,
            "D_argmax_text": token_text(ctx.tokenizer, yhat),
            "D_text": text_D,
            "D_label": label_D,
            "cos_u_b_yhat": cos_ub_yhat,
            "random_matched_cos_mean": safe_mean(rand_cos),
        }

        # Second-stage pairwise direction D2 = u_b - u_yhat.
        if yhat != int(b_div):
            d2_raw = W[int(b_div)] - W[yhat]
            d2 = d2_raw / torch.linalg.norm(d2_raw).clamp_min(1e-12)
            hook_D2 = MultiSuppressHookContext(
                ctx.model, P - 1, W_layers, [d_dir, d2], lam=args.intervention_lam)
            logits_D2, _ = logits_at_readout(ctx, prompt, hook_D2)
            hook_D2_g = MultiSuppressHookContext(
                ctx.model, P - 1, W_layers, [d_dir, d2], lam=args.intervention_lam)
            text_D2 = greedy_with_hook(
                ctx.model, ctx.tokenizer, prompt, args.max_length, ctx.input_device,
                hook_ctx=hook_D2_g, max_new_tokens=args.max_new_tokens)
            probs_D2 = torch.softmax(logits_D2, dim=-1)
            row.update({
                "D2_applied": 1,
                "D2_b_rank": rank_of_token(logits_D2, b_div),
                "D2_p_b": float(probs_D2[int(b_div)].item()),
                "D2_b_neighbor_prob": float(probs_D2[torch.tensor(related, device=ctx.input_device)].sum().item()),
                "D2_argmax": int(logits_D2.argmax().item()),
                "D2_argmax_text": token_text(ctx.tokenizer, int(logits_D2.argmax().item())),
                "D2_text": text_D2,
                "D2_label": behavior_label(text_D2, trip["gold_a"], trip["gold_b"]),
            })
        else:
            row.update({"D2_applied": 0})
        rows.append(row)

    summary = {
        "cell": ctx.cell,
        "n": len(rows),
        "base_b_rank_median": float(np.nanmedian([r["base_b_rank"] for r in rows])) if rows else float("nan"),
        "D_b_rank_median": float(np.nanmedian([r["D_b_rank"] for r in rows])) if rows else float("nan"),
        "base_p_b_mean": safe_mean([r["base_p_b"] for r in rows]),
        "D_p_b_mean": safe_mean([r["D_p_b"] for r in rows]),
        "base_b_neighbor_prob_mean": safe_mean([r["base_b_neighbor_prob"] for r in rows]),
        "D_b_neighbor_prob_mean": safe_mean([r["D_b_neighbor_prob"] for r in rows]),
        "D_random_matched_prob_mean": safe_mean([r["D_random_matched_prob"] for r in rows]),
        "cos_u_b_yhat_mean": safe_mean([r["cos_u_b_yhat"] for r in rows]),
        "random_matched_cos_mean": safe_mean([r["random_matched_cos_mean"] for r in rows]),
        "D_rescue_rate": safe_rate([r["D_label"] == "b" for r in rows]),
        "D2_rescue_rate": safe_rate([r.get("D2_label") == "b" for r in rows if r.get("D2_applied")]),
        "D2_p_b_mean": safe_mean([r.get("D2_p_b", np.nan) for r in rows]),
        "D2_b_rank_median": float(np.nanmedian([r.get("D2_b_rank", np.nan) for r in rows])) if rows else float("nan"),
    }
    json_dump(summary, os.path.join(args.out_dir, "rescue_ceiling_summary.json"))
    jsonl_dump(rows, os.path.join(args.out_dir, "rescue_ceiling_per_pair.jsonl"))
    return summary


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Rebuttal supplementary experiments for EKC.")
    p.add_argument("--model_name", required=True)
    p.add_argument("--model_short", required=True)
    p.add_argument("--dataset", required=True,
                   choices=["hotpot", "2wikimultihop", "musique",
                            "counterfact", "knowledge_conflict"])
    p.add_argument("--dataset_path", default="")
    p.add_argument("--dataset_config", default="distractor")
    p.add_argument("--dataset_load_size", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--device_map", default="",
                   help="Optional HF device_map. Empty means use --device; use auto for 30B+.")
    p.add_argument("--torch_dtype", default="bfloat16",
                   choices=["float16", "bfloat16", "float32"])
    p.add_argument("--attn_implementation", default="eager")
    p.add_argument("--max_length", type=int, default=0)
    p.add_argument("--max_new_tokens", type=int, default=12)
    p.add_argument("--scheme", default="mean", choices=["mean", "sum", "div"])
    p.add_argument("--ekc_root", default="outputs/ekc_matrix")
    p.add_argument("--traj_root", default="outputs/ekc_trajectory")
    p.add_argument("--tri_support_root", default="outputs/tri_support_matrix")
    p.add_argument("--tuned_lens_root", default="outputs/ekc_tuned_lens")
    p.add_argument("--output_root", default="outputs/rebuttal_supplements")
    p.add_argument("--out_dir", default="")
    p.add_argument("--experiments", default="all",
                   help=("Comma-separated subset: balanced_probe,evidence_direction,"
                         "nc_geometry,layer_topk,additive_patching,rescue_ceiling,all"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n_resampling_seeds", type=int, default=8)
    p.add_argument("--train_frac", type=float, default=0.7)
    p.add_argument("--ridge_alpha", type=float, default=100.0)
    p.add_argument("--no_center_probe_labels", action="store_true")
    p.add_argument("--o_multipliers", default="0,0.5,1.0")
    p.add_argument("--n_probe_per_group", type=int, default=160)
    p.add_argument("--n_balanced_per_group", type=int, default=80)
    p.add_argument("--n_nc_pairs", type=int, default=200)
    p.add_argument("--n_nc_intervention_pairs", type=int, default=20)
    p.add_argument("--nc_min_class_support", type=int, default=2)
    p.add_argument("--n_intervention_pairs", type=int, default=25)
    p.add_argument("--intervention_lam", type=float, default=1.0)
    p.add_argument("--window_mode_for_rebuttal", default="evidence_peak",
                   choices=["late_recollapse_band", "tau_down", "tau_down_to_end",
                            "late_band", "evidence_peak", "full_layers"])
    p.add_argument("--late_recollapse_min_frac", type=float, default=0.75)
    p.add_argument("--additive_alphas", default="-2,-1,-0.5,0.5,1,2")
    p.add_argument("--related_top_k", type=int, default=50)
    p.add_argument("--reuse_hidden_cache", action=argparse.BooleanOptionalAction,
                   default=True)
    return p.parse_args()


def selected_experiments(text: str) -> List[str]:
    all_names = [
        "balanced_probe",
        "evidence_direction",
        "nc_geometry",
        "layer_topk",
        "additive_patching",
        "rescue_ceiling",
    ]
    parts = [p.strip() for p in text.split(",") if p.strip()]
    if not parts or "all" in parts:
        return all_names
    unknown = sorted(set(parts) - set(all_names))
    if unknown:
        raise SystemExit(f"Unknown --experiments values: {unknown}")
    return parts


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    ctx = load_context(args)
    exps = selected_experiments(args.experiments)
    manifest = {
        "cell": ctx.cell,
        "model": args.model_name,
        "dataset": args.dataset,
        "experiments": exps,
        "outputs": {},
    }
    if "balanced_probe" in exps:
        manifest["outputs"]["balanced_probe"] = run_balanced_probe_experiment(ctx)
    if "evidence_direction" in exps:
        manifest["outputs"]["evidence_direction"] = run_evidence_direction_experiment(ctx)
    if "nc_geometry" in exps:
        manifest["outputs"]["nc_geometry"] = run_nc_geometry_experiment(ctx)
    if "layer_topk" in exps:
        manifest["outputs"]["layer_topk"] = run_layer_topk_experiment(ctx)
    if "additive_patching" in exps:
        manifest["outputs"]["additive_patching"] = run_additive_and_patching_experiment(ctx)
    if "rescue_ceiling" in exps:
        manifest["outputs"]["rescue_ceiling"] = run_rescue_ceiling_experiment(ctx)

    json_dump(manifest, os.path.join(args.out_dir, "rebuttal_supplements_manifest.json"))
    print("\nDone. Main output dir:")
    print(f"  {args.out_dir}")


if __name__ == "__main__":
    main()
