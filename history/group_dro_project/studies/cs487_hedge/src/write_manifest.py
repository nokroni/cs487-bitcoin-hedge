"""Write MANIFEST.json for a run folder: SHA-256 of every file, and the freeze the run was made under.

Usage:
    python -I -B write_manifest.py --dir <run dir> --run-id <id> --freeze <FREEZE.json>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I drops the script folder
import common as C  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, type=Path)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--freeze", required=True, type=Path)
    a = ap.parse_args()
    manifest = {
        "run_id": a.run_id, "written_utc": C.utc_now(),
        "freeze": {"file": str(a.freeze.resolve().relative_to(C.ROOT)).replace("\\", "/"), "sha256": C.sha256_file(a.freeze)},
        "files": {str(p.relative_to(a.dir)).replace("\\", "/"): {"bytes": p.stat().st_size, "sha256": C.sha256_file(p)}
                  for p in sorted(a.dir.rglob("*")) if p.is_file() and p.name != "MANIFEST.json"},
    }
    C.write_new_text(a.dir / "MANIFEST.json", json.dumps(manifest, indent=1) + "\n")
    print(f"{len(manifest['files'])} files in the manifest")


if __name__ == "__main__":
    main()
