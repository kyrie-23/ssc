#!/usr/bin/env python
"""Summarize the merged rebuttal/rebuttal2 run into one Markdown document."""

from __future__ import annotations

import argparse
import json
import math
import os
from typing import Any, Dict, Iterable, List, Optional


def parse_words(text: str) -> List[str]:
    return [x.strip() for x in text.replace(",", " ").split() if x.strip()]


def load_json(path: str) -> Optional[Dict[str, Any]]:
    if not os.path.isfile(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def get(d: Optional[Dict[str, Any]], path: Iterable[Any], default: Any = None) -> Any:
    cur: Any = d
    for key in path:
        if cur is None:
            return default
        if isinstance(cur, dict):
            cur = cur.get(key, default)
        elif isinstance(cur, list) and isinstance(key, int) and 0 <= key < len(cur):
            cur = cur[key]
        else:
            return default
    return cur


def is_num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def fnum(x: Any, digits: int = 2, na: str = "-") -> str:
    if not is_num(x):
        return na
    return f"{float(x):.{digits}f}"


def pct(x: Any, digits: int = 1, na: str = "-") -> str:
    if not is_num(x):
        return na
    return f"{100.0 * float(x):.{digits}f}%"


def fint(x: Any, na: str = "-") -> str:
    if not is_num(x):
        return na
    return str(int(round(float(x))))


def row(cells: List[str]) -> str:
    return "| " + " | ".join(cells) + " |"


def table(headers: List[str], rows: List[List[str]]) -> str:
    out = [row(headers), row(["---"] * len(headers))]
    out.extend(row(r) for r in rows)
    return "\n".join(out)


def selected_balanced_variant(summary: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    variants = get(summary, ["variants"], {}) or {}
    for name in (
        "balanced_o0_weighted",
        "balanced_o0_unweighted",
        "balanced_o0.5_weighted",
        "balanced_o0.5_unweighted",
    ):
        if name in variants:
            out = dict(variants[name])
            out["_name"] = name
            return out
    if variants:
        name = sorted(variants.keys())[0]
        out = dict(variants[name])
        out["_name"] = name
        return out
    return None


def selected_evidence_row(summary: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    rows = get(summary, ["rows"], []) or []
    for r in rows:
        if r.get("direction") == "minus_null" and r.get("eval_set") == "C_recollapse":
            return r
    for r in rows:
        if r.get("direction") == "minus_null" and r.get("eval_set") == "C":
            return r
    return rows[0] if rows else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--datasets", required=True)
    ap.add_argument("--rebuttal1_root", required=True)
    ap.add_argument("--rebuttal2_root", required=True)
    ap.add_argument("--tri_root", required=True)
    ap.add_argument("--ekc_root", required=True)
    ap.add_argument("--traj_root", required=True)
    ap.add_argument("--out_md", required=True)
    args = ap.parse_args()

    models = parse_words(args.models)
    datasets = parse_words(args.datasets)
    cells = [f"{m}_{d}" for m in models for d in datasets]

    records: List[Dict[str, Any]] = []
    for cell in cells:
        r1_dir = os.path.join(args.rebuttal1_root, cell)
        r2_dir = os.path.join(args.rebuttal2_root, cell)
        tri = load_json(os.path.join(args.tri_root, cell, "tri_support_summary.json"))
        traj = load_json(os.path.join(args.traj_root, cell, "ekc_trajectory_summary.json"))
        ekc = load_json(os.path.join(args.ekc_root, cell, "ekc_summary.json"))
        r1_manifest = load_json(os.path.join(r1_dir, "rebuttal_supplements_manifest.json"))
        r2_manifest = load_json(os.path.join(r2_dir, "rebuttal2_manifest.json"))
        balanced = load_json(os.path.join(r1_dir, "balanced_probe_summary.json"))
        evid = load_json(os.path.join(r1_dir, "evidence_direction_rebuttal_summary.json"))
        r1_topk = load_json(os.path.join(r1_dir, "layer_topk_ablation_summary.json"))
        rescue = load_json(os.path.join(r1_dir, "rescue_ceiling_summary.json"))
        nc1 = load_json(os.path.join(r1_dir, "nc_geometry_summary.json"))

        nc2 = load_json(os.path.join(r2_dir, "neural_collapse_summary.json"))
        r2_topk = load_json(os.path.join(r2_dir, "rebuttal2_topk_curve_summary.json"))
        longqa = load_json(os.path.join(r2_dir, "longqa_rebuttal2_summary.json"))
        sentiment = load_json(os.path.join(r2_dir, "sentiment_paragraph_summary.json"))
        source = load_json(os.path.join(r2_dir, "source_elicitation_audit_summary.json"))
        base = load_json(os.path.join(r2_dir, "base_instruct_acquisition_summary.json"))
        causal = load_json(os.path.join(r2_dir, "causal_prior_trace_summary.json"))

        rec = {
            "cell": cell,
            "model": cell.split("_", 1)[0],
            "dataset": cell.split("_", 1)[1],
            "tri": tri,
            "traj": traj,
            "ekc": ekc,
            "r1_manifest": r1_manifest,
            "r2_manifest": r2_manifest,
            "balanced": balanced,
            "evid": evid,
            "r1_topk": r1_topk,
            "rescue": rescue,
            "nc1": nc1,
            "nc2": nc2,
            "r2_topk": r2_topk,
            "longqa": longqa,
            "sentiment": sentiment,
            "source": source,
            "base": base,
            "causal": causal,
        }
        records.append(rec)

    completed = [r for r in records if r["r1_manifest"] and r["r2_manifest"]]
    r2_done = [r for r in records if r["r2_manifest"]]
    r1_done = [r for r in records if r["r1_manifest"]]

    lines: List[str] = []
    lines.append("# Full rebuttal + rebuttal2 results summary")
    lines.append("")
    lines.append("本总结由 `src/summarize_rebuttal_full.py` 自动生成，覆盖 7B `llama/qwen/mistral` 与指定 datasets；30B/model30b runs 明确排除。")
    lines.append("")
    lines.append("## 0. Run status")
    lines.append("")
    lines.append(f"- Planned cells: {len(records)}")
    lines.append(f"- Rebuttal.md completed cells: {len(r1_done)}")
    lines.append(f"- Rebuttal2.md completed cells: {len(r2_done)}")
    lines.append(f"- Both suites completed cells: {len(completed)}")
    lines.append("")

    status_rows = []
    for r in records:
        cell = r["cell"]
        status_rows.append([
            cell,
            "yes" if r["tri"] else "no",
            "yes" if r["traj"] else "no",
            "yes" if r["r1_manifest"] else "no",
            "yes" if r["r2_manifest"] else "no",
        ])
    lines.append(table(["cell", "tri", "trajectory", "rebuttal", "rebuttal2"], status_rows))
    lines.append("")

    lines.append("## 1. C / C-recollapse support")
    lines.append("")
    support_rows = []
    totals = {
        "F_N": 0,
        "C": 0,
        "C_recollapse": 0,
        "nc_C": 0,
        "nc_C_recollapse": 0,
        "nc_C_covered": 0,
        "nc_C_recollapse_covered": 0,
        "nc_D_covered": 0,
    }
    for r in records:
        groups = get(r["traj"], ["by_scheme", "mean", "groups"], {}) or {}
        c_eval = get(r["nc2"], ["n_C_eval"])
        cr_eval = get(r["nc2"], ["n_C_recollapse_eval"])
        covered = get(r["nc2"], ["covered_pairs_by_state"], {}) or {}
        cov_c = covered.get("s_minus_C:raw")
        cov_cr = covered.get("s_minus_C_recollapse:raw")
        cov_d = covered.get("s_minus_C_recollapse_D_suppressed_fixed_prototypes:raw")
        for k in ("F_N", "C", "C_recollapse"):
            if is_num(groups.get(k)):
                totals[k] += int(groups[k])
        for key, val in (
            ("nc_C", c_eval),
            ("nc_C_recollapse", cr_eval),
            ("nc_C_covered", cov_c),
            ("nc_C_recollapse_covered", cov_cr),
            ("nc_D_covered", cov_d),
        ):
            if is_num(val):
                totals[key] += int(val)
        support_rows.append([
            r["cell"],
            fint(groups.get("F_N")),
            fint(groups.get("C")),
            fint(groups.get("C_recollapse")),
            fint(c_eval),
            fint(cr_eval),
            fint(cov_c),
            fint(cov_cr),
            fint(cov_d),
        ])
    lines.append(table([
        "cell", "traj F_N", "traj C", "traj C_rec",
        "NC C eval", "NC C_rec eval", "C covered",
        "C_rec covered", "D-supp covered",
    ], support_rows))
    lines.append("")
    lines.append(
        "Pooled support: "
        f"trajectory F_N={totals['F_N']}, C={totals['C']}, C_recollapse={totals['C_recollapse']}; "
        f"rebuttal2 NC eval C={totals['nc_C']}, C_recollapse={totals['nc_C_recollapse']}; "
        f"prototype-covered C={totals['nc_C_covered']}, C_recollapse={totals['nc_C_recollapse_covered']}, "
        f"D-suppressed C_recollapse={totals['nc_D_covered']}."
    )
    lines.append("")
    lines.append("Interpretation: 这里的关键检查是 prototype-covered C/C_recollapse 是否随跨模型/跨数据集合并后变大；若单个 cell 仍很小，论文表述仍应使用 `NC-inspired prototype diagnostic` 而不是 full neural-collapse claim。")
    lines.append("")

    lines.append("## 2. Rebuttal.md evidence/probe checks")
    lines.append("")
    probe_rows = []
    for r in records:
        bv = selected_balanced_variant(r["balanced"])
        erow = selected_evidence_row(r["evid"])
        probe_rows.append([
            r["cell"],
            str(get(r["balanced"], ["valid_by_group", "F_N"], "-")),
            str(get(r["balanced"], ["valid_by_group", "C"], "-")),
            bv.get("_name", "-") if bv else "-",
            pct(get(bv, ["mid_b_frac_C_mean"]) if bv else None),
            pct(get(bv, ["final_b_frac_C_mean"]) if bv else None),
            pct(get(erow, ["positive_projection_mean_all_layers"]) if erow else None),
            fnum(get(erow, ["abs_cos_Vevid_D_lstar_mean"]) if erow else None, 3),
        ])
    lines.append(table([
        "cell", "F_N", "C", "probe variant", "C mid b-frac",
        "C final b-frac", "V_evid positive", "|cos(V,D)|",
    ], probe_rows))
    lines.append("")

    lines.append("## 3. Layer/top-k intervention")
    lines.append("")
    topk_rows = []
    for r in records:
        stats = get(r["r2_topk"], ["negative_layer_stats"], {}) or {}
        top1 = get(r["r2_topk"], ["conditions", "top1"], {}) or {}
        top5 = get(r["r2_topk"], ["conditions", "top5"], {}) or {}
        top10 = get(r["r2_topk"], ["conditions", "top10"], {}) or {}
        topall = get(r["r2_topk"], ["conditions", "top_all"], {}) or {}
        topk_rows.append([
            r["cell"],
            fint(get(r["r2_topk"], ["n_pairs"])),
            fnum(stats.get("N_eff_mean"), 2),
            fnum(stats.get("negative_D_mass_mean"), 2),
            fnum(stats.get("largest_abs_negative_layer_mean"), 1),
            pct(top1.get("post_binary_prefers_b_rate")),
            pct(top5.get("post_binary_prefers_b_rate")),
            pct(top10.get("post_binary_prefers_b_rate")),
            pct(topall.get("post_binary_prefers_b_rate")),
            pct(topall.get("exact_rescue_rate")),
        ])
    lines.append(table([
        "cell", "n", "N_eff", "neg mass", "largest layer",
        "top1 P(b)>P(a)", "top5", "top10", "all-neg", "all exact",
    ], topk_rows))
    lines.append("")

    lines.append("## 4. Long-form QA and sentiment paragraph")
    lines.append("")
    gen_rows = []
    for r in records:
        every = get(r["longqa"], ["interventions", "every_step"], {}) or {}
        first = get(r["longqa"], ["interventions", "first_step_only"], {}) or {}
        sent_base = get(r["sentiment"], ["interventions", "baseline"], {}) or {}
        sent_every = get(r["sentiment"], ["interventions", "every_step"], {}) or {}
        gen_rows.append([
            r["cell"],
            fnum(get(r["longqa"], ["sequence", "mid_seq_margin_mean"]), 3),
            fnum(get(r["longqa"], ["sequence", "final_seq_margin_mean"]), 3),
            pct(first.get("answer_entity_accuracy")),
            pct(every.get("answer_entity_accuracy")),
            pct(every.get("full_response_consistency")),
            pct(sent_base.get("follows_evidence_rate")),
            pct(sent_every.get("full_response_consistency")),
        ])
    lines.append(table([
        "cell", "LQA mid M", "LQA final M", "first ans acc",
        "every ans acc", "every full cons", "sent baseline evid",
        "sent every full cons",
    ], gen_rows))
    lines.append("")

    lines.append("## 5. Source audit, base-instruct, and causal trace")
    lines.append("")
    src_rows = []
    for r in records:
        top5 = get(r["causal"], ["top5_component_layers"], []) or []
        top = top5[0] if top5 else {}
        src_rows.append([
            r["cell"],
            fint(get(r["source"], ["n_facts"])),
            pct(get(r["source"], ["specific_source_claim_rate"])),
            fnum(get(r["source"], ["paraphrase_category_consistency_mean"]), 3),
            str(get(r["base"], ["stage_counts", "Base+/Instruct+"], "-")),
            pct(get(r["base"], ["stage_rates", "Base+/Instruct+"])),
            fnum(get(r["base"], ["delta_margin_mean"]), 2),
            f"{top.get('component', '-')}{top.get('layer', '-')}",
            fnum(top.get("causal_recovery_mean"), 2),
        ])
    lines.append(table([
        "cell", "source facts", "specific source", "source consistency",
        "Base+/Inst+", "Base+/Inst+ rate", "delta margin",
        "top causal", "top CR",
    ], src_rows))
    lines.append("")

    lines.append("## Suggested rebuttal wording")
    lines.append("")
    lines.append("1. Treat neural-collapse results conservatively unless the pooled prototype-covered C/C_recollapse support is large enough; phrase them as `NC-inspired answer-prototype geometry` or `target-decomposed prototype diagnostics`.")
    lines.append("2. Use top-k and effective-layer results as the main answer to the single-layer objection: if top-1 moves margins but top-5/top-10/all-negative are needed for robust binary flips, the mechanism is distributed over late layers.")
    lines.append("3. Use balanced probes and output-independent evidence directions to argue that evidence remains decodable in C/C_recollapse and is not merely an output-margin artifact.")
    lines.append("4. Use long-form QA only for sequence-level recollapse and every-step-vs-first-step intervention claims; do not overclaim full rationale recovery unless fact/format metrics are high.")
    lines.append("5. For source/acquisition claims, say base-vs-instruct bounds the acquisition stage and causal tracing localizes causal invocation, not permanent storage in a layer or an exact training document.")
    lines.append("")

    out_dir = os.path.dirname(args.out_md)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines).rstrip() + "\n")
    print(f"Saved: {args.out_md}")


if __name__ == "__main__":
    main()
