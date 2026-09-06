#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from typing import Any, Dict, List, Optional

import numpy as np
import torch

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from scripts.get_nc import (  # noqa: E402
    SUPPORT_DISPLAY,
    SUPPORT_VARIANTS,
    _run_nc_per_layer,
    plot_nc_curves,
)

DEFAULT_MODEL_DIR = "/jumbo/yaoqingyang/ckpts/Qwen2.5-7B-Instruct"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="NC suite for s-/s+/s0 vs layer")
    p.add_argument("--run_dir", required=True)
    p.add_argument("--model_dir", default=DEFAULT_MODEL_DIR,
                   help="Local checkpoint dir; lm_head rows are read from its "
                        "safetensors shards (no full model load)")
    p.add_argument("--kernel", default="log", choices=["log", "riesz", "both"])
    # Matches get_nc.py. Keep it >= K: neural_collapse's tiling breaks when the
    # final tile is 1 wide (e.g. tile_size=64 with K=65).
    p.add_argument("--tile_size", type=int, default=1024)
    p.add_argument("--suffix", default="_states",
                   help="Written as nc_per_layer{suffix}.csv / fig_nc_layers{suffix}.png")
    return p.parse_args()


def load_lm_head_rows(model_dir: str, token_ids: np.ndarray) -> torch.Tensor:
    """Read lm_head.weight[token_ids] straight off disk via safetensors slicing."""
    from safetensors import safe_open

    index_path = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.isfile(index_path):
        with open(index_path) as f:
            shard = json.load(f)["weight_map"]["lm_head.weight"]
    else:
        shard = "model.safetensors"
    with safe_open(os.path.join(model_dir, shard), framework="pt") as f:
        sl = f.get_slice("lm_head.weight")
        rows = [sl[int(t):int(t) + 1][0] for t in token_ids]
    return torch.stack(rows).to(torch.float32)


def load_states(run_dir: str) -> Dict[str, np.ndarray]:
    """Return {variant: H (N,L,d)} for every support state present in run_dir."""
    base = np.load(os.path.join(run_dir, "hidden_states.npz"), allow_pickle=True)
    states: Dict[str, np.ndarray] = {"s_minus": base["H_s_minus"]}

    extra_path = os.path.join(run_dir, "hidden_states_splus_s0.npz")
    if os.path.isfile(extra_path):
        extra = np.load(extra_path, allow_pickle=True)
        if not np.array_equal(extra["ids"], base["ids"]):
            raise SystemExit(f"{extra_path}: id order differs from hidden_states.npz")
        for variant in ("s_plus", "s_null"):
            key, ok_key = f"H_{variant}", f"ok_{variant}"
            if key not in extra.files:
                continue
            H = extra[key]
            n_ok = int(extra[ok_key].sum()) if ok_key in extra.files else H.shape[0]
            if n_ok == 0:
                print(f"  skipping {variant}: 0/{H.shape[0]} captured "
                      f"(rerun scripts/capture_states.py for this run)")
                continue
            if n_ok < H.shape[0]:
                print(f"  warning: {variant} has {H.shape[0] - n_ok} uncaptured rows "
                      "left in place (no filtering applied)")
            states[variant] = H
    return states


def write_csv(rows_by_variant: Dict[str, List[Dict[str, Any]]], path: str) -> None:
    first = next(iter(rows_by_variant.values()))[0]
    fieldnames = ["support", "layer"] + [k for k in first if k != "layer"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for variant, rows in rows_by_variant.items():
            for row in rows:
                w.writerow({"support": variant, **row})


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir

    base = np.load(os.path.join(run_dir, "hidden_states.npz"), allow_pickle=True)
    Y = base["Y"].astype(np.int64)
    class_mode = str(base["class_mode"])
    token_ids: Optional[np.ndarray] = (
        base["token_ids"] if "token_ids" in base.files else None
    )

    W: Optional[torch.Tensor] = None
    if class_mode == "answer_token" and token_ids is not None:
        cached = os.path.join(run_dir, "W_class_tokens.npy")
        if os.path.isfile(cached):
            W = torch.from_numpy(np.load(cached)).to(torch.float32)
        else:
            W = load_lm_head_rows(args.model_dir, token_ids)
            np.save(cached, W.numpy())
        print(f"W (lm_head class rows): {tuple(W.shape)}")

    states = load_states(run_dir)
    print(f"{run_dir}: N={len(Y)}, K={int(Y.max()) + 1}, "
          f"states={list(states)}, class_mode={class_mode}")

    rows_by_variant: Dict[str, List[Dict[str, Any]]] = {}
    for variant, _ in SUPPORT_VARIANTS:
        if variant not in states:
            continue
        print(f"NC suite for {SUPPORT_DISPLAY.get(variant, variant)} ({variant})")
        rows_by_variant[variant] = _run_nc_per_layer(
            states[variant], Y, W, args.tile_size, args.kernel,
        )

    csv_path = os.path.join(run_dir, f"nc_per_layer{args.suffix}.csv")
    fig_path = os.path.join(run_dir, f"fig_nc_layers{args.suffix}.png")
    write_csv(rows_by_variant, csv_path)
    plot_nc_curves(rows_by_variant, fig_path, args.kernel, class_mode)
    print(f"Wrote:\n  {csv_path}\n  {fig_path}")


if __name__ == "__main__":
    main()
