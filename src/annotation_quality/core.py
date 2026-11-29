"""Inspectable edit-distance and disagreement rules; no model training."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
import json
import logging
import math
from pathlib import Path
import tempfile
import unicodedata
from typing import Callable, Sequence


def normalize(text: str) -> str:
    return "".join(unicodedata.normalize("NFKC", text).split())


class Synonyms:
    """Direct within-group equivalence only; overlapping groups are not merged."""
    def __init__(self, groups: Sequence[Sequence[str]] = ()):
        self.groups = tuple(tuple(normalize(w) for w in group) for group in groups)
        self.pairs = {
            (a, b) for group in self.groups for a in group for b in group
        }

    def equivalent(self, a: str, b: str) -> bool:
        return a == b or (a, b) in self.pairs


def edit_distance(a: Sequence[str], b: Sequence[str],
                  equivalent: Callable[[str, str], bool] | None = None) -> int:
    """Levenshtein distance with zero-cost equivalent-token substitutions.

    Time O(len(a)*len(b)), memory O(len(b)); insertion/deletion cost is one.
    """
    equal = equivalent or (lambda x, y: x == y)
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (not equal(x, y))))
        previous = current
    return previous[-1]


def token_similarity(a: Sequence[str], b: Sequence[str],
                     equivalent: Callable[[str, str], bool] | None = None) -> float:
    denominator = max(len(a), len(b))
    return 1.0 if denominator == 0 else 1.0 - edit_distance(a, b, equivalent) / denominator


class Scorer:
    def __init__(self, synonym_file: Path):
        import jieba
        jieba.setLogLevel(logging.ERROR)
        payload = json.loads(Path(synonym_file).read_text(encoding="utf-8"))
        self.synonyms = Synonyms(payload["groups"])
        self.tokenizer = jieba.Tokenizer()
        self.tokenizer.tmp_dir = tempfile.gettempdir()
        self.tokenizer.initialize()
        # Both word baselines share these additions, isolating substitution cost.
        for word in sorted({w for group in self.synonyms.groups for w in group}):
            self.tokenizer.add_word(word)
        cow_path = Path(synonym_file).parent / "raw/wn-data-cmn.tab"
        cow_groups = defaultdict(list)
        if cow_path.exists():
            for line in cow_path.read_text(encoding="utf-8").splitlines():
                if not line or line.startswith("#"):
                    continue
                columns = line.split("\t")
                if len(columns) == 3 and columns[1] == "cmn:lemma":
                    cow_groups[columns[0]].append(columns[2])
        self.cow = Synonyms([list(dict.fromkeys(v)) for _, v in sorted(cow_groups.items())
                             if len(set(v)) >= 2])

    @lru_cache(maxsize=50000)
    def words(self, text: str) -> tuple[str, ...]:
        return tuple(self.tokenizer.cut(normalize(text), HMM=False))

    def score(self, a: str, b: str, model: str) -> float:
        a, b = normalize(a), normalize(b)
        if model == "character":
            return token_similarity(tuple(a), tuple(b))
        if model == "word":
            return token_similarity(self.words(a), self.words(b))
        if model == "word_synonym":
            return token_similarity(self.words(a), self.words(b), self.synonyms.equivalent)
        if model == "word_cow":
            if not self.cow.groups:
                raise RuntimeError("COW lexicon missing; run scripts/download_data.py")
            return token_similarity(self.words(a), self.words(b), self.cow.equivalent)
        raise ValueError(f"Unknown model: {model}")


def pairwise_flags(texts: Sequence[str], score: Callable[[str, str], float],
                   threshold: float = 0.8, fraction: float = 0.3) -> list[dict]:
    """Compare each result to other workers, excluding self-comparisons.

    A pair disagrees iff similarity < threshold. A result is flagged iff at
    least ceil(fraction * other_workers) comparisons disagree. n<2 is unassessed.
    """
    if not 0 <= threshold <= 1 or not 0 < fraction <= 1:
        raise ValueError("threshold must be in [0,1] and fraction in (0,1]")
    n = len(texts)
    counts = [0] * n
    for i in range(n):
        for j in range(i + 1, n):
            if score(texts[i], texts[j]) < threshold:
                counts[i] += 1
                counts[j] += 1
    required = math.ceil(fraction * (n - 1) - 1e-12) if n > 1 else None
    return [
        {"assessed": n > 1, "disagreements": counts[i], "peers": max(0, n - 1),
         "required": required, "flagged": n > 1 and counts[i] >= required}
        for i in range(n)
    ]


@dataclass(frozen=True)
class Annotation:
    task: str
    sentence: str
    channel: str
    worker: str
    text: str


def assess_annotations(records: Sequence[Annotation], score: Callable[[str, str], float],
                       threshold: float = 0.8, fraction: float = 0.3,
                       min_count_exclusive: int = 3, top_fraction: float = 0.1) -> dict:
    """Risk triage per task; grammar and fluency are separate comparison groups.

    Equal workloads are not assumed in code: exposure counts are emitted.
    The thesis's count-based rule is retained; unequal workload can bias it.
    """
    if not 0 < top_fraction <= 1:
        raise ValueError("top_fraction must be in (0,1]")
    groups = defaultdict(list)
    seen = set()
    for r in records:
        key = (r.task, r.sentence, r.channel, r.worker)
        if key in seen:
            raise ValueError(f"Duplicate annotation key: {key}")
        seen.add(key)
        groups[(r.task, r.sentence, r.channel)].append(r)
    counts, exposures = Counter(), Counter()
    details = []
    for group_key in sorted(groups):
        items = sorted(groups[group_key], key=lambda x: x.worker)
        flags = pairwise_flags([x.text for x in items], score, threshold, fraction)
        for item, flag in zip(items, flags):
            counts[(item.task, item.worker)] += int(flag["flagged"])
            exposures[(item.task, item.worker)] += int(flag["assessed"])
            details.append({"task": item.task, "sentence": item.sentence,
                            "channel": item.channel, "worker": item.worker, **flag})
    summaries = []
    for task in sorted({r.task for r in records}):
        workers = sorted({r.worker for r in records if r.task == task})
        ordered = sorted(workers, key=lambda w: (-counts[(task, w)], w))
        k = math.ceil(len(workers) * top_fraction)
        for rank, worker in enumerate(ordered, 1):
            c, e = counts[(task, worker)], exposures[(task, worker)]
            summaries.append({
                "task": task, "worker": worker, "flagged_units": c,
                "assessed_units": e, "flagged_fraction": c / e if e else None,
                "rank": rank, "top_k": k,
                "risk": c > min_count_exclusive and rank <= k,
            })
    return {"workers": summaries, "units": details}
