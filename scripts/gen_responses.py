#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from typing import Any, Dict, Optional

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_SRC = os.path.join(_ROOT, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from evidence_knowledge_competition import classify_pair, greedy_response

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from capture_states import rebuild_triplets  # noqa: E402

GROUP_CODE = {"F_N": 0, "C": 1, "O": -1}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Greedy responses + behavioral labels")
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
    p.add_argument("--gen_max_tokens", type=int, default=32)
    p.add_argument("--overwrite", action="store_true",
                   help="Ignore any existing tri_responses.jsonl and regenerate")
    return p.parse_args()


def load_cached(path: str) -> Dict[str, Dict[str, str]]:
    """Existing responses keyed by id, so an interrupted run can resume."""
    out: Dict[str, Dict[str, str]] = {}
    if not os.path.isfile(path):
        return out
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "id" in rec:
                out[str(rec["id"])] = rec
    return out


def main() -> None:
    args = parse_args()

    src_npz = os.path.join(args.run_dir, "hidden_states.npz")
    if not os.path.isfile(src_npz):
        raise SystemExit(f"Missing {src_npz}")
    ids = np.load(src_npz, allow_pickle=True)["ids"]
    N = len(ids)
    print(f"Target run: N={N}")

    print(f"Rebuilding triplets ({args.dataset}, n_pairs={args.n_pairs}, seed={args.seed})...")
    trips = rebuild_triplets(args.dataset, args.n_pairs, args.seed)
    gold = rebuild_gold(args.dataset, args.n_pairs, args.seed)
    missing = sum(1 for t in ids if str(t) not in trips)
    print(f"  {len(trips)} rebuilt; {missing}/{N} kept ids unmatched")
    if missing == N:
        raise SystemExit("No ids matched — check dataset/seed/n_pairs")

    jsonl_path = os.path.join(args.run_dir, "tri_responses.jsonl")
    cached = {} if args.overwrite else load_cached(jsonl_path)
    if cached:
        print(f"  resuming: {len(cached)} responses already cached")

    todo = [str(t) for t in ids if str(t) not in cached and str(t) in trips]
    if todo:
        dtype_map = {"float16": torch.float16, "bfloat16": torch.bfloat16,
                     "float32": torch.float32}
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

        mode = "w" if args.overwrite else "a"
        with open(jsonl_path, mode) as f:
            for tid in tqdm(todo, desc="greedy s+/s-/s0"):
                trip = trips[tid]
                ga, gb = gold.get(tid, ("", ""))
                rec: Dict[str, Any] = {"id": tid, "gold_a": ga, "gold_b": gb}
                for key, prompt_key in (("p_response", "prompt_plus"),
                                        ("m_response", "prompt"),
                                        ("s0_response", "prompt_null")):
                    prompt = trip.get(prompt_key, "")
                    rec[key] = greedy_response(
                        model, tokenizer, prompt, args.device, args.gen_max_tokens,
                    ) if prompt else ""
                f.write(json.dumps(rec) + "\n")
                f.flush()
                cached[tid] = rec
    else:
        print("All responses already cached — labelling only")

    groups = np.full(N, "O", dtype="<U3")
    codes = np.full(N, -1, dtype=np.int64)
    for i, tid in enumerate(ids):
        rec = cached.get(str(tid))
        if rec is None:
            continue
        g = classify_pair(
            rec.get("p_response", ""), rec.get("m_response", ""),
            rec.get("s0_response", ""), rec.get("gold_a", ""), rec.get("gold_b", ""),
        )
        groups[i] = g
        codes[i] = GROUP_CODE.get(g, -1)

    counts = Counter(groups.tolist())
    print(f"\nBehavioral groups: C (collapse, stuck with prior)={counts.get('C', 0)}  "
          f"F_N (flip to passage)={counts.get('F_N', 0)}  O (excluded)={counts.get('O', 0)}")

    dst = os.path.join(args.run_dir, "behavioral_labels.npz")
    np.savez_compressed(dst, ids=ids, group=groups, code=codes)
    print(f"Wrote {dst}")


def rebuild_gold(dataset: str, n_pairs: int, seed: int) -> Dict[str, tuple]:
    """id -> (gold_a, gold_b); shares the reconstruction used elsewhere."""
    from get_ab_alignment import rebuild_gold_answers
    return rebuild_gold_answers(dataset, n_pairs, seed)


if __name__ == "__main__":
    main()
