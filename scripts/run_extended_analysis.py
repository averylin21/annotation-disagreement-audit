"""Compute supplementary threshold-free trade-off, polarity-guard, and unequal-workload analyses.

Reads only the frozen experiment artifacts produced by scripts/run_experiments.py
and runs an end-to-end unequal-workload simulation through annotation_quality.core.
Outputs machine-readable results to results/extended_analysis.json without modifying
any manifest-tracked core result files.
"""
from __future__ import annotations

from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from annotation_quality.core import Annotation, assess_annotations


NEGATION_PATTERN = re.compile(r"没有|不|没|未|别")
WILSON_Z_95 = 1.959963984540054


def wilson_lcb(flagged: int, assessed: int, z: float = WILSON_Z_95) -> float:
    """95% Wilson score lower confidence bound for a binomial proportion."""
    if assessed <= 0:
        return 0.0
    p = flagged / assessed
    denom = 1.0 + (z * z) / assessed
    center = p + (z * z) / (2.0 * assessed)
    margin = z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * assessed)) / assessed)
    return max(0.0, (center - margin) / denom)


def mwu_auc(ref_scores: np.ndarray, pert_scores: np.ndarray) -> float:
    """Exact area under the sensitivity-burden curve: P(S_pert < S_ref) + 0.5 P(S_pert == S_ref)."""
    diff = pert_scores[:, None] - ref_scores[None, :]
    return float(((diff < 0).sum() + 0.5 * (diff == 0).sum()) / diff.size)


def exact_tradeoff_curve(ref_scores: np.ndarray, pert_scores: np.ndarray) -> list[dict]:
    """Exact step-free vertices of (reference alarm rate, perturbation detection rate)."""
    thresholds = np.unique(np.concatenate([[0.0], ref_scores, pert_scores, [1.0 + 1e-9]]))
    fprs = (ref_scores[:, None] < thresholds[None, :]).mean(axis=0)
    tprs = (pert_scores[:, None] < thresholds[None, :]).mean(axis=0)
    order = np.lexsort((tprs, fprs))
    return [
        {
            "threshold": float(min(1.0, thresholds[idx])),
            "reference_alarm": float(fprs[idx]),
            "perturbation_detection": float(tprs[idx]),
        }
        for idx in order
    ]


def build_unequal_workload_simulation(config: dict) -> dict:
    """End-to-end simulation via assess_annotations with >=5 workers per sentence.

    All three ranking rules apply the same C_w > 3 eligibility threshold from the
    thesis. Every flagged sentence has exactly one dissenting worker and at least
    four agreeing workers, isolating workload and sample-size effects from the
    k <= 4 small-group cascade.
    """
    good, bad = "学生按时完成了今天的作业。", "森林里的动物正在寻找食物。"
    score_fn = lambda a, b: 1.0 if a == b else 0.0
    min_excl = config["minimum_flagged_exclusive"]

    # 100 sentences total; (worker, assessed_units, target_flags, profile_en, profile_zh)
    specs = [
        ("w01", 100, 10, "High volume, 10% rate", "高工作量 (10% 分歧率)"),
        ("w02", 100, 10, "High volume, 10% rate", "高工作量 (10% 分歧率)"),
        ("w03", 60, 6, "Medium volume, 10% rate", "中工作量 (10% 分歧率)"),
        ("w04", 60, 6, "Medium volume, 10% rate", "中工作量 (10% 分歧率)"),
        ("w05", 60, 6, "Medium volume, 10% rate", "中工作量 (10% 分歧率)"),
        ("w06", 60, 6, "Medium volume, 10% rate", "中工作量 (10% 分歧率)"),
        ("w07", 40, 4, "Medium volume, 10% rate", "中工作量 (10% 分歧率)"),
        ("w08", 20, 9, "Moderate volume, 45% rate", "中等样本 (45% 分歧率)"),
        ("w09", 8, 4, "Small eligible sample, 50% rate", "小样本过门槛 (50% 分歧率)"),
        ("w10", 40, 2, "Below C > 3 threshold", "未达 C > 3 门槛"),
    ]
    n_sentences = 100
    # Coverage design (every sentence 0..99 gets 5 to 7 workers):
    # w01, w02: 0..99 (2 on all 100)
    # w03: 0..59; w04: 40..99; w05: 0..39 + 80..99; w06: 0..19 + 60..99
    # Check count of {w03..w06} per 20-sentence block:
    #   0..19: w03,w05,w06 (3) -> +w01,w02 = 5
    #  20..39: w03,w05     (2) -> +w01,w02 + w07 (0..39) = 5
    #  40..59: w03,w04     (2) -> +w01,w02 + w10 (40..79) = 5
    #  60..79: w04,w06     (2) -> +w01,w02 + w10 (40..79) = 5
    #  80..99: w04,w05,w06 (3) -> +w01,w02 = 5
    # Plus w08 (0..19) and w09 (20..27) -> 5 to 6 workers on every sentence!
    assignments = {
        "w01": list(range(0, 100)),
        "w02": list(range(0, 100)),
        "w03": list(range(0, 60)),
        "w04": list(range(40, 100)),
        "w05": list(range(0, 40)) + list(range(80, 100)),
        "w06": list(range(0, 20)) + list(range(60, 100)),
        "w07": list(range(0, 40)),
        "w08": list(range(0, 20)),
        "w09": list(range(20, 28)),
        "w10": list(range(40, 80)),
    }
    used_dissent_sentences: set[int] = set()
    dissent_sentences: dict[str, set[int]] = {}
    alloc_order = ["w09", "w08", "w07", "w10", "w03", "w04", "w05", "w06", "w01", "w02"]
    target_map = {w: f for w, _, f, _, _ in specs}
    for worker in alloc_order:
        needed = target_map[worker]
        chosen = []
        for s in assignments[worker]:
            if s not in used_dissent_sentences:
                chosen.append(s)
                used_dissent_sentences.add(s)
                if len(chosen) == needed:
                    break
        if len(chosen) != needed:
            raise RuntimeError(f"Could not allocate disjoint dissent sentences for {worker}")
        dissent_sentences[worker] = set(chosen)

    records = []
    for s in range(n_sentences):
        sentence_workers = [w for w, _, _, _, _ in specs if s in assignments[w]]
        assert len(sentence_workers) >= 5
        for worker in sentence_workers:
            text = bad if s in dissent_sentences[worker] else good
            records.append(Annotation("unequal_workload", f"s{s:02d}", "grammar", worker, text))

    result = assess_annotations(
        records,
        score_fn,
        threshold=config["fixed_similarity_threshold"],
        fraction=config["disagreement_fraction"],
        min_count_exclusive=min_excl,
        top_fraction=config["top_fraction"],
    )
    meta = {w: (role_en, role_zh) for w, _, _, role_en, role_zh in specs}
    rows = []
    for w_row in result["workers"]:
        c = w_row["flagged_units"]
        n = w_row["assessed_units"]
        lcb = wilson_lcb(c, n)
        role_en, role_zh = meta[w_row["worker"]]
        rows.append({
            "worker": w_row["worker"],
            "role_en": role_en,
            "role_zh": role_zh,
            "flagged_units": c,
            "assessed_units": n,
            "flagged_rate": c / n,
            "wilson_95_lcb": lcb,
            "eligible": c > min_excl,
            "rank_count_all": w_row["rank"],
            "selected_original_rule": w_row["risk"],
        })

    # Rank eligible (C > 3) workers consistently under all three criteria
    eligible_rows = [r for r in rows if r["eligible"]]
    by_count = sorted(eligible_rows, key=lambda r: (-r["flagged_units"], r["worker"]))
    by_rate = sorted(eligible_rows, key=lambda r: (-r["flagged_rate"], r["worker"]))
    by_lcb = sorted(eligible_rows, key=lambda r: (-r["wilson_95_lcb"], r["worker"]))

    count_ranks = {r["worker"]: i for i, r in enumerate(by_count, 1)}
    rate_ranks = {r["worker"]: i for i, r in enumerate(by_rate, 1)}
    lcb_ranks = {r["worker"]: i for i, r in enumerate(by_lcb, 1)}
    for r in rows:
        r["rank_count"] = count_ranks.get(r["worker"])
        r["rank_rate"] = rate_ranks.get(r["worker"])
        r["rank_wilson_lcb"] = lcb_ranks.get(r["worker"])

    rows.sort(key=lambda r: r["worker"])
    return {
        "n_sentences": n_sentences,
        "min_count_exclusive": min_excl,
        "min_workers_per_sentence": min(
            sum(1 for w, _, _, _, _ in specs if s in assignments[w])
            for s in range(n_sentences)
        ),
        "max_workers_per_sentence": max(
            sum(1 for w, _, _, _, _ in specs if s in assignments[w])
            for s in range(n_sentences)
        ),
        "top_1_by_raw_count": by_count[0]["worker"],
        "top_1_by_raw_rate": by_rate[0]["worker"],
        "top_1_by_wilson_lcb": by_lcb[0]["worker"],
        "workers": rows,
    }


def cluster_bootstrap_hybrid(
    held_ref: list[dict],
    base_thresh: float,
    hyb_thresh: float,
    neg_mismatch_fn,
    seed: int,
    replicates: int,
) -> dict:
    """Paired source-cluster bootstrap comparing hybrid(hyb_thresh) vs base(base_thresh)."""
    grouped = defaultdict(lambda: [0, 0, 0])
    for r in held_ref:
        b_flag = int(float(r["word_cow"]) < base_thresh)
        h_flag = int((float(r["word_cow"]) < hyb_thresh) or neg_mismatch_fn(r))
        g = r["source_group"]
        grouped[g][0] += b_flag
        grouped[g][1] += h_flag
        grouped[g][2] += 1
    arr = np.array([grouped[k] for k in sorted(grouped)], dtype=float)
    rng = np.random.default_rng(seed)
    ids = rng.integers(0, len(arr), size=(replicates, len(arr)))
    samp = arr[ids].sum(axis=1)
    base_rates = samp[:, 0] / samp[:, 2]
    hyb_rates = samp[:, 1] / samp[:, 2]
    deltas = hyb_rates - base_rates
    tot = arr.sum(axis=0)
    return {
        "base_threshold": base_thresh,
        "hybrid_threshold": hyb_thresh,
        "base_reference_flagged": int(tot[0]),
        "hybrid_reference_flagged": int(tot[1]),
        "added_reference_flagged": int(tot[1] - tot[0]),
        "n_reference": int(tot[2]),
        "base_reference_alarm": float(tot[0] / tot[2]),
        "hybrid_reference_alarm": float(tot[1] / tot[2]),
        "hybrid_reference_ci95": [float(x) for x in np.quantile(hyb_rates, [0.025, 0.975])],
        "delta_reference_alarm": float((tot[1] - tot[0]) / tot[2]),
        "delta_reference_ci95": [float(x) for x in np.quantile(deltas, [0.025, 0.975])],
    }


def main() -> None:
    config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    seed = config["seed"]
    replicates = config["bootstrap_replicates"]
    budget = config["calibration_alarm_budget"]

    with (ROOT / "results/split_manifest.csv").open(encoding="utf-8-sig") as f:
        split_rows = list(csv.DictReader(f))
    max_refs_by_split = {
        sp: max(int(r["references"]) for r in split_rows if r["split"] == sp)
        for sp in ("calibration", "heldout")
    }

    with (ROOT / "results/reference_pairs.csv").open(encoding="utf-8-sig") as f:
        ref_rows = list(csv.DictReader(f))
    with (ROOT / "results/perturbation_pairs.csv").open(encoding="utf-8-sig") as f:
        pert_rows = list(csv.DictReader(f))

    cal_ref = [r for r in ref_rows if r["split"] == "calibration"]
    held_ref = [r for r in ref_rows if r["split"] == "heldout"]
    del_pert = [r for r in pert_rows if r["kind"] == "delete_span_20pct"]
    neg_pert = [r for r in pert_rows if r["kind"] == "insert_negation"]

    models = config["models"]
    main_models = ["character", "word", "word_cow"]

    # 1. Threshold-free Trade-off Curve + paired 340-cluster bootstrap AUCs
    all_groups = sorted({r["source_group"] for r in del_pert} | {r["source_group"] for r in held_ref})
    ref_by_g = defaultdict(list)
    for r in held_ref:
        ref_by_g[r["source_group"]].append(r)
    del_by_g = defaultdict(list)
    for r in del_pert:
        del_by_g[r["source_group"]].append(r)

    ref_arr = {m: [np.array([float(r[m]) for r in ref_by_g[g]], dtype=float) for g in all_groups] for m in models}
    del_arr = {m: [np.array([float(r[m]) for r in del_by_g[g]], dtype=float) for g in all_groups] for m in models}

    rng = np.random.default_rng(seed)
    n_g = len(all_groups)
    boot_aucs = {m: np.empty(replicates, dtype=float) for m in models}
    for b in range(replicates):
        idx = rng.integers(0, n_g, size=n_g)
        for m in models:
            rs = np.concatenate([ref_arr[m][i] for i in idx if ref_arr[m][i].size > 0])
            ds = np.concatenate([del_arr[m][i] for i in idx if del_arr[m][i].size > 0])
            boot_aucs[m][b] = mwu_auc(rs, ds)

    auc_summary = {}
    tradeoff_curves = {}
    for m in models:
        rs = np.array([float(r[m]) for r in held_ref], dtype=float)
        ds = np.array([float(r[m]) for r in del_pert], dtype=float)
        pt = mwu_auc(rs, ds)
        lo, hi = np.quantile(boot_aucs[m], [0.025, 0.975])
        auc_summary[m] = {"auc": pt, "ci95": [float(lo), float(hi)]}
        if m in main_models:
            tradeoff_curves[m] = exact_tradeoff_curve(rs, ds)

    paired_auc_diffs = {}
    for left, right in [("word", "word_cow"), ("character", "word_cow"), ("character", "word")]:
        diff_pt = auc_summary[right]["auc"] - auc_summary[left]["auc"]
        diff_boot = boot_aucs[right] - boot_aucs[left]
        lo, hi = np.quantile(diff_boot, [0.025, 0.975])
        paired_auc_diffs[f"{right}_minus_{left}"] = {
            "difference": float(diff_pt),
            "ci95": [float(lo), float(hi)],
        }

    # 2. Calibration-budget matched operating points (0.01 threshold grid, calibration-only selection)
    grid = [i / 100.0 for i in range(101)]
    budget_table = []
    for bval in [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]:
        entry = {"calibration_budget": bval, "models": {}}
        for m in main_models:
            cal_s = np.array([float(r[m]) for r in cal_ref], dtype=float)
            held_s = np.array([float(r[m]) for r in held_ref], dtype=float)
            del_s = np.array([float(r[m]) for r in del_pert], dtype=float)
            t = max(g for g in grid if (cal_s < g).mean() <= bval)
            entry["models"][m] = {
                "threshold": float(t),
                "calibration_alarm": float((cal_s < t).mean()),
                "heldout_alarm": float((held_s < t).mean()),
                "heldout_flagged": int((held_s < t).sum()),
                "delete_span_detection": float((del_s < t).mean()),
                "delete_span_flagged": int((del_s < t).sum()),
            }
        budget_table.append(entry)

    # 3. Minimal explicit substring polarity/negation guard audit (including proper 5% recalibration!)
    def neg_mismatch(row: dict) -> bool:
        return len(NEGATION_PATTERN.findall(row["a"])) != len(NEGATION_PATTERN.findall(row["b"]))

    cal_hybrid_060 = sum((float(r["word_cow"]) < 0.60) or neg_mismatch(r) for r in cal_ref)
    hyb_valid = [
        t for t in grid
        if sum((float(r["word_cow"]) < t) or neg_mismatch(r) for r in cal_ref) / len(cal_ref) <= budget
    ]
    hyb_cal_t = max(hyb_valid)
    cal_hybrid_recal = sum((float(r["word_cow"]) < hyb_cal_t) or neg_mismatch(r) for r in cal_ref)

    negation_guard = {
        "cue_pattern": NEGATION_PATTERN.pattern,
        "standalone_calibration_mismatch": {
            "flagged": int(sum(neg_mismatch(r) for r in cal_ref)),
            "n": len(cal_ref),
            "rate": float(sum(neg_mismatch(r) for r in cal_ref) / len(cal_ref)),
        },
        "standalone_heldout_mismatch": {
            "flagged": int(sum(neg_mismatch(r) for r in held_ref)),
            "n": len(held_ref),
            "rate": float(sum(neg_mismatch(r) for r in held_ref) / len(held_ref)),
        },
        "standalone_negation_perturbation_detected": {
            "flagged": int(sum(neg_mismatch(r) for r in neg_pert)),
            "n": len(neg_pert),
            "rate": float(sum(neg_mismatch(r) for r in neg_pert) / len(neg_pert)),
        },
        "uncalibrated_bolt_on_at_0.60_calibration": {
            "flagged": int(cal_hybrid_060),
            "n": len(cal_ref),
            "rate": float(cal_hybrid_060 / len(cal_ref)),
        },
        "recalibrated_5pct_threshold": float(hyb_cal_t),
        "recalibrated_5pct_calibration": {
            "flagged": int(cal_hybrid_recal),
            "n": len(cal_ref),
            "rate": float(cal_hybrid_recal / len(cal_ref)),
        },
        "combined_with_word_cow": {},
        "collateral_examples": [],
    }

    configs_hyb = [
        ("fixed_0.80", 0.80, 0.80),
        ("recalibrated_5pct", 0.60, hyb_cal_t),
        ("bolton_0.60", 0.60, 0.60),
    ]
    for label, base_t, hyb_t in configs_hyb:
        stats = cluster_bootstrap_hybrid(held_ref, base_t, hyb_t, neg_mismatch, seed, replicates)
        cal_base = sum(float(r["word_cow"]) < base_t for r in cal_ref)
        cal_hyb_c = sum((float(r["word_cow"]) < hyb_t) or neg_mismatch(r) for r in cal_ref)
        neg_base = sum(float(r["word_cow"]) < base_t for r in neg_pert)
        neg_hyb = sum((float(r["word_cow"]) < hyb_t) or neg_mismatch(r) for r in neg_pert)
        del_sim_total = sum(float(r["word_cow"]) < hyb_t for r in del_pert)
        del_sim_excl = sum((float(r["word_cow"]) < hyb_t) and (not neg_mismatch(r)) for r in del_pert)
        del_both = sum((float(r["word_cow"]) < hyb_t) and neg_mismatch(r) for r in del_pert)
        del_cue_excl = sum((float(r["word_cow"]) >= hyb_t) and neg_mismatch(r) for r in del_pert)
        del_hyb = del_sim_excl + del_both + del_cue_excl
        stats.update({
            "base_calibration_flagged": int(cal_base),
            "base_calibration_alarm": float(cal_base / len(cal_ref)),
            "hybrid_calibration_flagged": int(cal_hyb_c),
            "hybrid_calibration_alarm": float(cal_hyb_c / len(cal_ref)),
            "base_negation_detected": int(neg_base),
            "hybrid_negation_detected": int(neg_hyb),
            "n_negation": len(neg_pert),
            "base_negation_rate": float(neg_base / len(neg_pert)),
            "hybrid_negation_rate": float(neg_hyb / len(neg_pert)),
            "hybrid_delete_span_sim_only": int(del_sim_total),
            "hybrid_delete_span_sim_exclusive": int(del_sim_excl),
            "hybrid_delete_span_both": int(del_both),
            "hybrid_delete_span_cue_exclusive": int(del_cue_excl),
            "hybrid_delete_span_total": int(del_hyb),
            "n_delete_span": len(del_pert),
            "hybrid_delete_span_rate": float(del_hyb / len(del_pert)),
        })
        negation_guard["combined_with_word_cow"][label] = stats

    for r in held_ref:
        if float(r["word_cow"]) >= 0.80 and neg_mismatch(r) and r["id"] in {"699", "247", "185", "344"}:
            negation_guard["collateral_examples"].append({
                "id": r["id"],
                "ref_a": int(r["ref_a"]),
                "ref_b": int(r["ref_b"]),
                "word_cow": float(r["word_cow"]),
                "a": r["a"],
                "b": r["b"],
            })

    # 3b. Audit the mechanical insert_negation perturbation probe itself
    mid_word_targets = ("但是", "可是", "社会", "机会")
    mid_word_hits = []
    flagged_080_neg = []
    for r in neg_pert:
        a, b = r["a"], r["b"]
        idx = next((i for i in range(len(a)) if a[i] != b[i]), len(a))
        for w in mid_word_targets:
            if idx > 0 and a[idx - 1 : idx + 1] == w:
                mid_word_hits.append({"id": r["id"], "word": w})
        if float(r["word_cow"]) < 0.80:
            flagged_080_neg.append({
                "id": r["id"],
                "word_cow": float(r["word_cow"]),
                "a": a,
                "b": b,
                "split_word": a[idx - 1 : idx + 1] if idx > 0 else "",
            })
    negation_probe_audit = {
        "n_probes": len(neg_pert),
        "four_word_list": list(mid_word_targets),
        "inserted_inside_four_words_count": len(mid_word_hits),
        "flagged_at_0.80_word_cow": flagged_080_neg,
    }

    # 4. Unequal-workload ranking simulation (uniform C > 3 eligibility)
    unequal_workload = build_unequal_workload_simulation(config)

    output = {
        "source_clusters": n_g,
        "max_references_by_split": max_refs_by_split,
        "bootstrap_replicates": replicates,
        "seed": seed,
        "tradeoff_auc": auc_summary,
        "paired_auc_differences": paired_auc_diffs,
        "calibration_budget_matched": budget_table,
        "tradeoff_curves": tradeoff_curves,
        "negation_probe_audit": negation_probe_audit,
        "negation_guard_audit": negation_guard,
        "unequal_workload_simulation": unequal_workload,
    }
    out_path = ROOT / "results/extended_analysis.json"
    out_path.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")
    print("Max refs by split:", max_refs_by_split)
    print("Recalibrated hybrid 5% threshold:", hyb_cal_t,
          "cal:", f"{cal_hybrid_recal}/{len(cal_ref)} ({cal_hybrid_recal/len(cal_ref)*100:.2f}%)",
          "held:", f"{negation_guard['combined_with_word_cow']['recalibrated_5pct']['hybrid_reference_flagged']}/602",
          f"({negation_guard['combined_with_word_cow']['recalibrated_5pct']['hybrid_reference_alarm']*100:.2f}%)")
    print("Unequal workload (all C > 3) top-1:",
          "count->", unequal_workload["top_1_by_raw_count"],
          "rate->", unequal_workload["top_1_by_raw_rate"],
          "wilson_lcb->", unequal_workload["top_1_by_wilson_lcb"])


if __name__ == "__main__":
    main()
