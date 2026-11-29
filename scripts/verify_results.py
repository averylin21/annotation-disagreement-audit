"""Verify the recorded numerical experiment against its source and data files."""
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
manifest = json.loads((ROOT / "results/run_manifest.json").read_text())
checked = 0
for relative, expected in manifest["input_sha256"].items():
    path = ROOT / relative
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise SystemExit(f"Input changed: {relative}; rerun the experiment before using saved results.")
    checked += 1
for filename, expected in manifest["output_sha256"].items():
    path = ROOT / "results" / filename
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise SystemExit(f"Result checksum mismatch: {filename}")
    checked += 1
print(f"Verified {checked} input/output checksums.")
