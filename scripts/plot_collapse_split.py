#!/usr/bin/env python3

from __future__ import annotations

import argparse
import collections
import json
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from transformers import AutoTokenizer

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_SRC = os.path.join(_ROOT, "src")
for p in (_SRC, os.path.dirname(os.path.abspath(__file__))):
    if p not in sys.path:
        sys.path.insert(0, p)

from evidence_knowledge_competition import (  # noqa: E402
    classify_pair,
    classify_pair_token_collapse,
)
from ekc_circuit_utils import candidate_first_div_token_ids  # noqa: E402

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False

DATASETS = [("qwen_hotpot_2k", "hotpot", "HotpotQA"),
            ("qwen_2wikimultihop_2k", "2wikimultihop", "2WikiMultihop"),
            ("qwen_musique_2k", "musique", "MuSiQue")]
PILES = [("C", "collapse (kept prior a)", "C2"),
         ("F_N", "flip (took context b)", "C1"),
         ("O", "other (neither)", "C7")]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Alignment curves split by behaviour")
    p.add_argument("--root", default="nc_out")
    p.add_argument("--align_dir_suffix", default="m2",
                   help="Subdir of the run dir holding ab_alignment_per_example.npz")
    p.add_argument("--state", default="s_minus",
                   choices=["s_minus", "s_plus", "s_null"])
    p.add_argument("--late_from", type=int, default=20,
                   help="Late-layer window start for the change statistic")
    p.add_argument("--n_boot", type=int, default=5000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--model_name", default="Qwen/Qwen2.5-7B-Instruct",
                   help="Only the tokenizer is loaded (CPU, no GPU needed); "
                        "used by --collapse_rule token")
    p.add_argument("--collapse_rule", default="token", choices=["soft", "token"],
                   help="token (default, new strategy): collapse (C) = the "
                        "model's first predicted token under s⁻ equals a_div; "
                        "O (other) kept as a third pile. "
                        "soft (legacy): classify_pair's soft-match rule, O dropped.")
    p.add_argument("--out", default="nc_out/fig_collapse_split_behavioral.png")
    return p.parse_args()


def load_labels(
    run_dir: str, ids: np.ndarray, tokenizer, collapse_rule: str,
) -> np.ndarray:
    """Behavioral group per example, aligned to ids; '?' when not generated."""
    path = os.path.join(run_dir, "tri_responses.jsonl")
    lab: Dict[str, str] = {}
    if os.path.isfile(path):
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                p_resp = r.get("p_response", "")
                m_resp = r.get("m_response", "")
                s0_resp = r.get("s0_response", "")
                gold_a = r.get("gold_a", "")
                gold_b = r.get("gold_b", "")
                if collapse_rule == "token":
                    try:
                        a_div, _, _ = candidate_first_div_token_ids(tokenizer, gold_a, gold_b)
                    except Exception:
                        a_div = -1
                    group = classify_pair_token_collapse(
                        p_resp, m_resp, s0_resp, gold_a, gold_b, a_div, tokenizer,
                    )
                else:
                    group = classify_pair(p_resp, m_resp, s0_resp, gold_a, gold_b)
                lab[str(r.get("id"))] = group
    return np.array([lab.get(str(i), "?") for i in ids])


def orthogonalized_alignments(
    H: np.ndarray, a_div: np.ndarray, b_div: np.ndarray, ok: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Symmetrically orthogonalised (Loewdin) a- and b-directions, plus the
    shared/difference basis they rotate from.

    M[a] and M[b] are strongly correlated here (the counterfactual answer is
    built to share gold_a's surface type, so both prototypes land in the same
    format cluster; measured c is 0.5-0.73). Raw cosines therefore rise
    together whatever the model does.

    Naively projecting each prototype out of the other does NOT fix this: the
    residuals come out at cos = -c, i.e. anti-correlated as strongly as the
    originals were correlated, which manufactures dissociations. The two
    prototypes span a 2-D plane, so there are only two degrees of freedom and
    the shared part has to be assigned somewhere; splitting it evenly is the
    only symmetric choice.

        p = normalise(u_a + u_b)     shared      (both move together)
        q = normalise(u_a - u_b)     difference  (discriminates a vs b)
        e_a = (p + q)/sqrt(2)        a-side, orthogonal to e_b
        e_b = (p - q)/sqrt(2)        b-side

    p and q are exactly orthogonal for any c, and so are e_a and e_b. Generic
    sharpening loads equally on e_a and e_b; a-specific movement loads on e_a
    only -- which is what makes "a rises while b stays flat" testable.

    Prototypes are leave-one-out, as elsewhere. Returns (N, L) arrays.
    """
    N, L, _ = H.shape
    keys = ("a_lowdin", "b_lowdin", "shared", "difference")
    out = {k: np.full((N, L), np.nan) for k in keys}
    ca = collections.Counter(a_div[ok].tolist())
    cb = collections.Counter(b_div[ok].tolist())

    for ell in range(L):
        Hl = H[:, ell, :].astype(np.float64)
        mu = Hl.mean(axis=0)
        Hc = Hl - mu

        def loo(labels, counts):
            proto = np.zeros((N, Hl.shape[1]))
            valid = np.zeros(N, dtype=bool)
            for c, n in counts.items():
                if n < 2:
                    continue
                idx = np.flatnonzero((labels == c) & ok)
                if idx.size < 2:
                    continue
                tot = Hl[idx].sum(axis=0)
                proto[idx] = (tot - Hl[idx]) / (idx.size - 1) - mu
                valid[idx] = True
            return proto, valid

        Ma, va = loo(a_div, ca)
        Mb, vb = loo(b_div, cb)
        m = va & vb & ok
        if not m.any():
            continue

        A, B, X = Ma[m], Mb[m], Hc[m]
        ua = A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)
        ub = B / np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-12)

        p = ua + ub
        q = ua - ub
        p = p / np.maximum(np.linalg.norm(p, axis=1, keepdims=True), 1e-12)
        q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
        e_a = (p + q) / np.sqrt(2.0)
        e_b = (p - q) / np.sqrt(2.0)

        for key, V in (("a_lowdin", e_a), ("b_lowdin", e_b),
                       ("shared", p), ("difference", q)):
            nv = np.linalg.norm(V, axis=1)
            nx = np.linalg.norm(X, axis=1)
            good = (nv > 1e-9) & (nx > 1e-9)
            vals = np.full(int(m.sum()), np.nan)
            vals[good] = np.sum(X[good] * V[good], axis=1) / (nx[good] * nv[good])
            out[key][np.flatnonzero(m), ell] = vals
    return out


def boot_ci(v: np.ndarray, n_boot: int, rng: np.random.Generator) -> Tuple[float, float, float]:
    """Mean and percentile CI; NaN-safe."""
    v = v[np.isfinite(v)]
    if v.size == 0:
        return float("nan"), float("nan"), float("nan")
    if v.size == 1:
        return float(v[0]), float("nan"), float("nan")
    idx = rng.integers(0, v.size, size=(n_boot, v.size))
    means = v[idx].mean(axis=1)
    return float(v.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    stats: Dict[str, Any] = {}
    panels: List[Tuple[str, Dict[str, Any]]] = []

    tokenizer = None
    if args.collapse_rule == "token":
        tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)

    for run, ds, title in DATASETS:
        run_dir = os.path.join(args.root, run)
        align_dir = os.path.join(run_dir, args.align_dir_suffix)
        npz = os.path.join(align_dir, "ab_alignment_per_example.npz")
        if not os.path.isfile(npz):
            print(f"skip {ds}: missing {npz}")
            continue
        pe = np.load(npz, allow_pickle=True)
        aa = pe[f"align_a_{args.state}"]
        bb = pe[f"align_b_{args.state}"]
        ids = pe["ids"]
        groups = load_labels(run_dir, ids, tokenizer, args.collapse_rule)

        # Same examples for both tracks: a usable prototype on each side.
        # Checked at the last layer, not all layers -- the readout position is
        # the same token for every prompt, so the layer-0 embeddings are
        # identical, centre to zero, and give a NaN cosine for everyone.
        paired = np.isfinite(aa[:, -1]) & np.isfinite(bb[:, -1])

        hs = np.load(os.path.join(run_dir, "hidden_states.npz"), allow_pickle=True)
        orth = orthogonalized_alignments(
            hs[f"H_{args.state}"], pe["a_div"], pe["b_div"], paired,
        )
        tracks = {"a_raw": aa, "b_raw": bb,
                  "a_lowdin": orth["a_lowdin"], "b_lowdin": orth["b_lowdin"],
                  "shared": orth["shared"], "difference": orth["difference"]}

        entry: Dict[str, Any] = {"n_paired": int(paired.sum()), "piles": {}}
        curves: Dict[str, Any] = {}
        L = aa.shape[1] - 1
        for code, label, colour in PILES:
            m = paired & (groups == code)
            n = int(m.sum())
            if n == 0:
                continue
            rec: Dict[str, Any] = {"n": n}
            for name, arr in tracks.items():
                d = arr[m][:, L] - arr[m][:, args.late_from]
                mu_, lo, hi = boot_ci(d, args.n_boot, rng)
                rec[f"delta_{name}"] = {"mean": mu_, "ci": [lo, hi]}
            entry["piles"][code] = rec
            curves[code] = ({k: np.nanmean(v[m], axis=0) for k, v in tracks.items()},
                            n, label, colour)
        stats[ds] = entry
        panels.append((title, curves))

    with open(os.path.join(args.root, "collapse_split_behavioral.json"), "w") as f:
        json.dump(stats, f, indent=2)

    for ds, e in stats.items():
        print(f"\n=== {ds} (paired n={e['n_paired']}) ===")
        for code, v in e["piles"].items():
            print(f"  {code:>4} n={v['n']:>3}")
            for name in ("a_raw", "b_raw", "a_lowdin", "b_lowdin",
                         "shared", "difference"):
                d = v[f"delta_{name}"]
                star = "" if (d["ci"][0] <= 0 <= d["ci"][1]) else "  *"
                print(f"       d_{name:<9} {d['mean']:+.4f} "
                      f"[{d['ci'][0]:+.4f},{d['ci'][1]:+.4f}]{star}")

    if not HAS_MPL or not panels:
        return
    rows = [("a_raw", "b_raw", "raw prototypes (correlated)"),
            ("a_lowdin", "b_lowdin", "Löwdin-orthogonalised a vs b"),
            ("shared", "difference", "shared (solid) vs difference (dashed)")]
    fig, axes = plt.subplots(len(rows), len(panels),
                             figsize=(5.6 * len(panels), 4.2 * len(rows)),
                             squeeze=False)
    for r, (ka, kb, rowtitle) in enumerate(rows):
        for c, (title, curves) in enumerate(panels):
            ax = axes[r][c]
            for code, (means, n, label, colour) in curves.items():
                x = np.arange(len(means[ka]))
                sa = ka.split("_")[0] if "_" in ka else ka
                sb = kb.split("_")[0] if "_" in kb else kb
                ax.plot(x, means[ka], color=colour, ls="-", label=f"{label} n={n} — {sa}")
                ax.plot(x, means[kb], color=colour, ls="--", label=f"{label} n={n} — {sb}")
            ax.axvline(args.late_from, color="k", lw=0.7, alpha=0.3)
            ax.axhline(0, color="k", lw=0.7, alpha=0.3)
            ax.set_xlabel("layer"); ax.set_ylabel("cosine")
            ax.set_title(f"{title} — {rowtitle}", fontsize=9)
            if c == 0:
                ax.legend(fontsize=7)
    fig.suptitle("Prototype alignment under s⁻, split by the model's actual answer "
                 "(solid = a, dashed = b)", fontsize=11)
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
