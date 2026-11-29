"""Download pinned public MuCGEC development data; retain provenance and license."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
COMMIT = "39221934ee4ccf07801879136a75dd7e11319977"
BASE = f"https://raw.githubusercontent.com/HillZhang1999/MuCGEC/{COMMIT}/"
FILES = {
    "MuCGEC_dev.txt": "data/MuCGEC/MuCGEC_dev.txt",
    "README.upstream.md": "data/MuCGEC/README.md",
    "LICENSE.MuCGEC.txt": "LICENSE",
}
COW_COMMIT = "406bf83b3c507a3d1f26e88252d5d66893fd36bf"
COW_BASE = f"https://raw.githubusercontent.com/omwn/omw-data/{COW_COMMIT}/wns/cow/"


def main():
    dest = ROOT / "data" / "raw"
    dest.mkdir(parents=True, exist_ok=True)
    entries = []
    urls = {name: BASE + path for name, path in FILES.items()}
    urls.update({"wn-data-cmn.tab": COW_BASE + "wn-data-cmn.tab",
                 "LICENSE.COW.txt": COW_BASE + "LICENSE",
                 "citation.COW.bib": COW_BASE + "citation.bib"})
    for name, url in urls.items():
        content = urllib.request.urlopen(url, timeout=60).read()
        (dest / name).write_bytes(content)
        entries.append({"file": name, "url": url, "bytes": len(content),
                        "sha256": hashlib.sha256(content).hexdigest()})
        print(name, len(content), entries[-1]["sha256"])
    manifest = {
        "repository": "https://github.com/HillZhang1999/MuCGEC",
        "commit": COMMIT,
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "paper": "https://aclanthology.org/2022.naacl-main.227/",
        "cow_repository": "https://github.com/omwn/omw-data",
        "cow_commit": COW_COMMIT,
        "files": entries,
    }
    (dest / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
