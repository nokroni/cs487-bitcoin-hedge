"""Verify the files of a data run against its MANIFEST.json. Standard library only.

Data files must match their recorded size and SHA-256 exactly. The run log and
the step logs are append-only and were still open when the manifest was written,
so for them the manifest pins a prefix: the first recorded bytes must hash to
the recorded SHA-256. Files on disk that the manifest does not list are reported.

Usage:
    python -I -B verify_manifest.py --data-dir <data dir>
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True, type=Path)
    a = ap.parse_args()
    manifest = json.loads((a.data_dir / "MANIFEST.json").read_text(encoding="utf-8"))
    exact = prefix = 0
    problems = []
    for rel, entry in manifest["files"].items():
        path = a.data_dir / rel
        if not path.is_file():
            problems.append(f"missing: {rel}")
            continue
        data = path.read_bytes()
        append_only = rel == "RUN_LOG.jsonl" or rel.startswith("logs/")
        if append_only:
            ok = len(data) >= entry["bytes"] and hashlib.sha256(data[: entry["bytes"]]).hexdigest() == entry["sha256"]
            prefix += ok
        else:
            ok = len(data) == entry["bytes"] and hashlib.sha256(data).hexdigest() == entry["sha256"]
            exact += ok
        if not ok:
            problems.append(f"changed: {rel}")
    on_disk = {str(p.relative_to(a.data_dir)).replace("\\", "/") for p in a.data_dir.rglob("*") if p.is_file()}
    unlisted = sorted(on_disk - set(manifest["files"]) - {"MANIFEST.json"})
    print(json.dumps({"run_id": manifest["run_id"], "listed": len(manifest["files"]), "exact_match": exact,
                      "append_only_prefix_match": prefix, "problems": problems, "files_not_in_manifest": unlisted,
                      "manifest_sha256": hashlib.sha256((a.data_dir / "MANIFEST.json").read_bytes()).hexdigest()}, indent=1))
    sys.exit(0 if not problems else 1)


if __name__ == "__main__":
    main()
