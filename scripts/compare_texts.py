"""Show all four similarities and the actual tokenization for two sentences."""
import argparse
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from annotation_quality.core import Scorer

parser = argparse.ArgumentParser()
parser.add_argument("text_a")
parser.add_argument("text_b")
args = parser.parse_args()
scorer = Scorer(ROOT / "data/synonym_groups.json")
print(json.dumps({
    "tokens_a": scorer.words(args.text_a),
    "tokens_b": scorer.words(args.text_b),
    "similarities": {m: scorer.score(args.text_a, args.text_b, m)
                     for m in ["character", "word", "word_synonym", "word_cow"]}
}, ensure_ascii=False, indent=2))
