#!/usr/bin/env python3

from __future__ import annotations

import argparse
import os
import sys
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_SRC = os.path.join(_ROOT, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from multihop_data_loader import load_samples
from layer_tri_support import _auto_max_length
from tri_support_construction import build_tri_support_triplets
from ekc_circuit_utils import find_decoder_layers
from ekc_tuned_lens import capture_readout_hidden_states

VARIANTS = [("s_plus", "prompt_plus"), ("s_null", "prompt_null")]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Capture s_plus/s_null hidden states")
    p.add_argument("--run_dir", required=True)
    p.add_argument("--dataset", required=True,
                   choices=["hotpot", "2wikimultihop", "musique"])
    p.add_argument("--model_name", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--torch_dtype", default="bfloat16",
                   choices=["float16", "bfloat16", "float32"])
    p.add_argument("--n_pairs", type=int, default=2000,
                   help="Must match the get_nc.py run that wrote run_dir")
    p.add_argument("--seed", type=int, default=42,
                   help="Must match the get_nc.py run that wrote run_dir")
    p.add_argument("--max_length", type=int, default=0)
    return p.parse_args()


def rebuild_triplets(dataset: str, n_pairs: int, seed: int) -> Dict[str, Dict[str, Any]]:
    """Map triplet id -> flattened record, mirroring get_nc.py load_triplets.

    The raw triplet keeps its prompts in nested s_minus/s_plus/s_null dicts;
    flatten them to the prompt/prompt_plus/prompt_null keys the capture loop
    reads (same shape as get_nc.py's _trip_record).
    """
    raw = load_samples(dataset, sample_size=max(n_pairs * 3, 500), seed=seed)
    built = build_tri_support_triplets(raw, seed=seed, drop_if_no_construction=True)
    out: Dict[str, Dict[str, Any]] = {}
    for i, t in enumerate(built):
        if len(out) >= n_pairs:
            break
        sm = t.get("s_minus") or {}
        if not sm.get("prompt"):
            continue
        sp = t.get("s_plus") or {}
        sn = t.get("s_null") or {}
        out[str(t.get("id", i))] = {
            "prompt": sm["prompt"],
            "prompt_plus": sp.get("prompt", ""),
            "prompt_null": sn.get("prompt", ""),
        }
    return out


def main() -> None:
    args = parse_args()

    src_npz = os.path.join(args.run_dir, "hidden_states.npz")
    if not os.path.isfile(src_npz):
        raise SystemExit(f"Missing {src_npz}")
    z = np.load(src_npz, allow_pickle=True)
    ids = z["ids"]
    N, L, d = z["H_s_minus"].shape
    print(f"Target run: N={N}, layers={L}, d={d}")

    print(f"Rebuilding triplets ({args.dataset}, n_pairs={args.n_pairs}, seed={args.seed})...")
    trips = rebuild_triplets(args.dataset, args.n_pairs, args.seed)
    missing = sum(1 for t in ids if str(t) not in trips)
    print(f"  {len(trips)} rebuilt; {missing}/{N} kept ids unmatched")
    if missing == N:
        raise SystemExit("No ids matched — check dataset/seed/n_pairs")

    dtype_map = {"float16": torch.float16, "bfloat16": torch.bfloat16,
                 "float32": torch.float32}
    max_length = args.max_length or _auto_max_length(args.dataset, args.model_name)

    print(f"Loading model: {args.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype=dtype_map[args.torch_dtype],
        device_map=args.device if args.device != "cpu" else None,
        trust_remote_code=True,
    )
    if args.device == "cpu":
        model = model.to(args.device)
    model.eval()
    n_layers = len(find_decoder_layers(model))

    out: Dict[str, np.ndarray] = {}
    for variant, _ in VARIANTS:
        out[f"H_{variant}"] = np.zeros((N, L, d), dtype=np.float32)
        out[f"ok_{variant}"] = np.zeros(N, dtype=bool)

    for variant, prompt_key in VARIANTS:
        H_out = out[f"H_{variant}"]
        ok_out = out[f"ok_{variant}"]
        for i, tid in enumerate(tqdm(ids, desc=f"forward {variant}")):
            trip = trips.get(str(tid))
            if trip is None:
                continue
            prompt = trip.get(prompt_key, "")
            if not prompt:
                continue
            H = capture_readout_hidden_states(
                model, tokenizer, prompt, max_length, args.device,
            )
            if H is None or H.shape[0] != n_layers + 1 or H.shape != (L, d):
                continue
            H_out[i] = H.astype(np.float32)
            ok_out[i] = True
        print(f"  {variant}: {int(ok_out.sum())}/{N} captured")

    dst = os.path.join(args.run_dir, "hidden_states_splus_s0.npz")
    np.savez_compressed(dst, ids=ids, **out)
    print(f"Wrote {dst}")


if __name__ == "__main__":
    main()
