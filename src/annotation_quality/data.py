"""Public reference parsing and source-grouped deterministic split."""
import hashlib
from pathlib import Path
from .core import normalize


def load_mucgec(path: Path):
    rows, excluded = [], []
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        parts = line.split("\t")
        if len(parts) < 3:
            raise ValueError(f"Malformed input at line {number}")
        item_id, source, *references = parts
        if "无法标注" in references:
            excluded.append({"id": item_id, "reason": "unannotatable"})
            continue
        if any("[缺失成分]" in x for x in references):
            excluded.append({"id": item_id, "reason": "placeholder"})
            continue
        references = [source if x == "没有错误" else x for x in references]
        references = list(dict.fromkeys(normalize(x) for x in references if normalize(x)))
        if not references:
            raise ValueError(f"No usable reference for {item_id}")
        rows.append({"id": item_id, "source": normalize(source), "references": references})
    return rows, excluded


def assign_splits(rows, seed: int, fraction: float):
    """Identical normalized source sentences always stay in the same partition."""
    groups = sorted({r["source"] for r in rows},
                    key=lambda source: hashlib.sha256(f"{seed}|{source}".encode()).hexdigest())
    cut = int(len(groups) * fraction)
    calibration = set(groups[:cut])
    return [{**r, "source_group": hashlib.sha256(r["source"].encode()).hexdigest(),
             "split": "calibration" if r["source"] in calibration else "heldout"}
            for r in rows]
