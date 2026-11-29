"""Run the declared study and emit auditable, machine-readable results."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import itertools
import json
import math
from pathlib import Path
import platform
import random
import sys
import csv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from annotation_quality.core import Annotation, Scorer, assess_annotations, normalize, pairwise_flags
from annotation_quality.data import assign_splits, load_mucgec


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"Refusing to create ambiguous empty CSV: {path}")
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def bootstrap_rate(rows, field, threshold, seed, repeats):
    """Cluster bootstrap by source sentence, preserving all pairs in each cluster."""
    import numpy as np
    grouped = defaultdict(lambda: [0, 0])
    for r in rows:
        grouped[r["source_group"]][0] += int(r[field] < threshold)
        grouped[r["source_group"]][1] += 1
    if not grouped:
        return {"rate": None, "ci95": None, "n": 0, "clusters": 0, "flagged": 0}
    array = np.array([grouped[k] for k in sorted(grouped)], dtype=float)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(array), size=(repeats, len(array)))
    sample = array[indices].sum(axis=1)
    values = sample[:, 0] / sample[:, 1]
    totals = array.sum(axis=0)
    return {"rate": float(totals[0] / totals[1]),
            "ci95": [float(x) for x in np.quantile(values, [0.025, 0.975])],
            "n": int(totals[1]), "clusters": len(array), "flagged": int(totals[0])}


def bootstrap_difference(rows, left, right, threshold, seed, repeats):
    """Paired cluster interval for right-minus-left accepted-pair alarm rate."""
    import numpy as np
    grouped = defaultdict(lambda: [0, 0])
    for r in rows:
        grouped[r["source_group"]][0] += int(r[right] < threshold) - int(r[left] < threshold)
        grouped[r["source_group"]][1] += 1
    if not grouped:
        return {"difference": None, "ci95": None}
    array = np.array([grouped[k] for k in sorted(grouped)], dtype=float)
    rng = np.random.default_rng(seed)
    ids = rng.integers(0, len(array), size=(repeats, len(array)))
    totals = array[ids].sum(axis=1)
    rates = totals[:, 0] / totals[:, 1]
    return {"difference": float(array[:, 0].sum() / array[:, 1].sum()),
            "ci95": [float(x) for x in np.quantile(rates, [0.025, 0.975])]}


def make_pairs(rows, scorer, models):
    pairs = []
    for item in rows:
        for i, j in itertools.combinations(range(len(item["references"])), 2):
            a, b = item["references"][i], item["references"][j]
            pairs.append({"id": item["id"], "source_group": item["source_group"],
                          "split": item["split"], "ref_a": i, "ref_b": j,
                          "a": a, "b": b,
                          **{m: scorer.score(a, b, m) for m in models}})
    return pairs


def make_perturbations(rows, scorer, models, seed):
    """Artificial disturbances, not expert-labeled incorrect annotations."""
    heldout = [r for r in rows if r["split"] == "heldout"]
    output = []
    for i, item in enumerate(heldout):
        text = item["references"][0]
        random_local = random.Random(f"{seed}:{item['id']}")
        candidates = {}
        if len(text) >= 5:
            width = max(1, math.ceil(len(text) * 0.2))
            start = random_local.randrange(len(text) - width + 1)
            candidates["delete_span_20pct"] = text[:start] + text[start + width:]
        # One-character insertion in front of a selected modal/copular verb.
        for verb in ["可以", "应该", "能够", "喜欢", "同意", "认为", "希望", "是", "会", "能"]:
            at = text.find(verb)
            if at >= 0:
                candidates["insert_negation"] = text[:at] + "不" + text[at:]
                break
        for offset in range(1, len(heldout)):
            other = heldout[(i + offset) % len(heldout)]
            replacement = other["references"][0]
            if other["source_group"] != item["source_group"] and replacement != text:
                candidates["unrelated_reference"] = replacement
                break
        for kind, disturbed in candidates.items():
            output.append({"id": item["id"], "source_group": item["source_group"],
                           "split": "heldout", "kind": kind, "a": text, "b": disturbed,
                           **{m: scorer.score(text, disturbed, m) for m in models}})
    return output


def simulations(scorer, output, config):
    """Controlled rule checks, independent of public reference identities."""
    good, bad = "学生按时完成了今天的作业。", "森林里的动物正在寻找食物。"
    score = lambda a, b: scorer.score(a, b, "word_cow")
    small_groups = []
    for n in [2, 3, 4, 5, 6, 10, 20]:
        flags = pairwise_flags([good] * (n - 1) + [bad], score,
                               config["fixed_similarity_threshold"],
                               config["disagreement_fraction"])
        small_groups.append({"workers": n, "healthy": n - 1,
                             "healthy_flagged": sum(r["flagged"] for r in flags[:-1]),
                             "disturbed_flagged": flags[-1]["flagged"],
                             "required_disagreements": flags[0]["required"]})
    records = [Annotation("simulation", f"s{s:02d}", "grammar", f"w{w:02d}",
                          bad if w >= 8 else good) for s in range(20) for w in range(10)]
    risk = assess_annotations(records, score, config["fixed_similarity_threshold"],
                              config["disagreement_fraction"],
                              config["minimum_flagged_exclusive"], config["top_fraction"])
    risk["provenance"] = "20 constructed sentences; ten simulated workers, two altered workers; not empirical worker data."
    write_json(output / "simulated_worker_risk.json", risk)
    write_json(output / "simulated_annotations.json", [r.__dict__ for r in records])
    selected = [r["worker"] for r in risk["workers"] if r["risk"]]
    return {"small_groups": small_groups, "top_budget": {
        "simulated_workers": 10, "disturbed_workers": ["w08", "w09"],
        "selected": selected, "detected_disturbed": len(set(selected) & {"w08", "w09"}),
        "note": "A top-10% cap permits one selected worker; two disturbed workers cannot both be selected."
    }}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    config = json.loads((ROOT / "config.json").read_text())
    seed, models = config["seed"], config["models"]
    source = ROOT / "data/raw/MuCGEC_dev.txt"
    provenance = json.loads((ROOT / "data/raw/manifest.json").read_text())
    for entry in provenance["files"]:
        path = ROOT / "data/raw" / entry["file"]
        if sha(path) != entry["sha256"]:
            raise RuntimeError(f"Raw file checksum mismatch: {path}")
    data, excluded = load_mucgec(source)
    rows = assign_splits(data, seed, config["calibration_fraction"])
    scorer = Scorer(ROOT / "data/synonym_groups.json")
    print("Scoring public reference pairs...", flush=True)
    pairs = make_pairs(rows, scorer, models)
    write_csv(out / "reference_pairs.csv", pairs)
    write_csv(out / "split_manifest.csv",
              [{"id": r["id"], "source_group": r["source_group"],
                "split": r["split"], "references": len(r["references"])} for r in rows])
    print("Scoring controlled perturbations...", flush=True)
    perturbations = make_perturbations(rows, scorer, models, seed)
    write_csv(out / "perturbation_pairs.csv", perturbations)
    cal = [r for r in pairs if r["split"] == "calibration"]
    held = [r for r in pairs if r["split"] == "heldout"]
    threshold = config["fixed_similarity_threshold"]
    steps = round(1 / config["threshold_grid_step"])
    grid = [i / steps for i in range(steps + 1)]
    curves, metrics, calibrated = [], {}, {}
    for model in models:
        valid = [t for t in grid if sum(r[model] < t for r in cal) / len(cal)
                 <= config["calibration_alarm_budget"]]
        selected = max(valid)
        calibrated[model] = selected
        for t in grid:
            curves.append({"model": model, "threshold": t,
                           "calibration_reference_alarm": sum(r[model] < t for r in cal) / len(cal),
                           "heldout_reference_alarm": sum(r[model] < t for r in held) / len(held)})
        metrics[model] = {}
        for label, t in [("fixed", threshold), ("calibrated", selected)]:
            metrics[model][label] = {
                "threshold": t,
                "accepted_reference_alarm": bootstrap_rate(
                    held, model, t, seed, config["bootstrap_replicates"]),
                "perturbation_detection": {
                    kind: bootstrap_rate([r for r in perturbations if r["kind"] == kind],
                                         model, t, seed, config["bootstrap_replicates"])
                    for kind in sorted({r["kind"] for r in perturbations})
                },
            }
    write_csv(out / "threshold_sweep.csv", curves)
    diagnostics = json.loads((ROOT / "data/diagnostics.json").read_text())
    diagnostic_rows = [{**r, **{m: scorer.score(r["a"], r["b"], m) for m in models}}
                       for r in diagnostics["pairs"]]
    write_csv(out / "diagnostic_pairs.csv", diagnostic_rows)
    improved = [r for r in held if r["word_synonym"] > r["word"] + 1e-12]
    crossed = [r for r in held if r["word"] < threshold <= r["word_synonym"]]
    # Complete lists are kept, not only illustrative examples.
    write_json(out / "synonym_affected_pairs.json", improved)
    cow_improved = [r for r in held if r["word_cow"] > r["word"] + 1e-12]
    cow_crossed = [r for r in held if r["word"] < threshold <= r["word_cow"]]
    write_json(out / "cow_affected_pairs.json", cow_improved)
    examples = {
        "selection": "Top five synonym score changes and lowest-scoring accepted pairs on heldout data; illustrative, not representative samples.",
        "largest_synonym_changes": sorted(improved, key=lambda r: (-(r["word_synonym"] - r["word"]), r["id"]))[:5],
        "largest_cow_changes": sorted(cow_improved, key=lambda r: (-(r["word_cow"] - r["word"]), r["id"]))[:5],
        "lowest_accepted_similarity": sorted(held, key=lambda r: (r["word_cow"], r["id"]))[:5],
    }
    write_json(out / "examples.json", examples)
    simulations_result = simulations(scorer, out, config)
    summary = {
        "study_date": config["study_date"],
        "data": {
            "raw_rows": len(data) + len(excluded), "excluded_rows": len(excluded),
            "exclusion_counts": dict(Counter(x["reason"] for x in excluded)),
            "exclusions": excluded, "usable_rows": len(data),
            "unique_source_groups": len({r["source_group"] for r in rows}),
            "reference_count_distribution": dict(sorted(Counter(len(r["references"]) for r in rows).items())),
            "multi_reference_rows": sum(len(r["references"]) >= 2 for r in rows),
            "calibration_rows": sum(r["split"] == "calibration" for r in rows),
            "heldout_rows": sum(r["split"] == "heldout" for r in rows),
            "calibration_pairs": len(cal), "heldout_pairs": len(held),
            "heldout_pair_source_groups": len({r["source_group"] for r in held}),
            "perturbations": dict(sorted(Counter(r["kind"] for r in perturbations).items())),
        },
        "metrics": metrics,
        "synonym_ablation": {
            "heldout_affected_pairs": len(improved),
            "heldout_pairs_rescued_at_fixed_threshold": len(crossed),
            "paired_alarm_difference_vs_word": bootstrap_difference(
                held, "word", "word_synonym", threshold, seed, config["bootstrap_replicates"]),
            "lexicon_groups": len(scorer.synonyms.groups),
            "lexicon_unique_terms": len({w for g in scorer.synonyms.groups for w in g}),
        },
        "cow_ablation": {
            "heldout_affected_pairs": len(cow_improved),
            "heldout_pairs_rescued_at_fixed_threshold": len(cow_crossed),
            "paired_alarm_difference_vs_word": bootstrap_difference(
                held, "word", "word_cow", threshold, seed, config["bootstrap_replicates"]),
            "lexicon_groups": len(scorer.cow.groups),
            "lexicon_unique_terms": len({w for g in scorer.cow.groups for w in g}),
        },
        "simulations": simulations_result,
        "interpretation_constraints": [
            "Reference-pair alarm rate is a proxy for flagging acceptable alternatives, not expert-labeled worker error rate.",
            "Perturbation detection is a controlled stress test, not real-world precision/recall or original thesis performance.",
            "Public references do not preserve worker identity; worker-level findings are synthetic rule checks only.",
            "Bootstrap intervals quantify this fixed public split, not domain transfer uncertainty.",
            "Synonym-matching score cannot decrease relative to the same word tokenizer by construction.",
        ],
    }
    write_json(out / "summary.json", summary)
    files = [ROOT / "config.json", ROOT / "data/synonym_groups.json",
             ROOT / "data/diagnostics.json", source, ROOT / "data/raw/wn-data-cmn.tab",
             *sorted((ROOT / "src").rglob("*.py")), Path(__file__)]
    manifest = {
        "run_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(), "platform": platform.platform(),
        "packages": {p: importlib.metadata.version(p) for p in ["jieba", "numpy", "matplotlib", "reportlab"]},
        "jieba_dictionary_sha256": sha(Path(importlib.metadata.distribution("jieba").locate_file("jieba/dict.txt"))),
        "input_sha256": {str(p.relative_to(ROOT)): sha(p) for p in files},
        "output_sha256": {p.name: sha(p) for p in sorted(out.iterdir())
                          if p.is_file() and p.suffix in (".json", ".csv") and p.name != "run_manifest.json"},
    }
    write_json(out / "run_manifest.json", manifest)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
