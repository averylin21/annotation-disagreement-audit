"""Apply the reconstructed worker-triage rule to a task JSON file."""
import argparse
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from annotation_quality.core import Annotation, Scorer, assess_annotations

parser = argparse.ArgumentParser()
parser.add_argument("input", type=Path)
parser.add_argument("--model", choices=["character", "word", "word_synonym", "word_cow"], default="word_cow")
parser.add_argument("--threshold", type=float, default=0.8)
parser.add_argument("--disagreement-fraction", type=float, default=0.3)
parser.add_argument("--top-fraction", type=float, default=0.1)
parser.add_argument("--output", type=Path)
args = parser.parse_args()
records = [Annotation(**r) for r in json.loads(args.input.read_text())]
scorer = Scorer(ROOT / "data/synonym_groups.json")
result = assess_annotations(records, lambda a, b: scorer.score(a, b, args.model),
                            args.threshold, args.disagreement_fraction,
                            top_fraction=args.top_fraction)
text = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
if args.output:
    args.output.write_text(text, encoding="utf-8")
else:
    print(text)
