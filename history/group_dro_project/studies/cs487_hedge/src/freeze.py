"""Freeze records: SHA-256 of the protocol, the code, the data manifest and the handoff sums.

Usage:
    python -I -B freeze.py write  --name FREEZE01 --protocol-dir <dir> --data-manifest <MANIFEST.json> --out <json>
    python -I -B freeze.py verify --freeze <json>
    python -I -B freeze.py model  --name MODEL_FREEZE01 --freeze <json> --selected <SELECTED01.json> --out <json>

`verify` fails if any frozen file changed, or if a code file was added or removed.
"""
from __future__ import annotations

import argparse
import json
import sys
from importlib import metadata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I drops the script folder
import common as C  # noqa: E402

CODE_ROOT = Path(__file__).resolve().parents[1]


def rel(path: Path) -> str:
    """Path relative to the project root; an absolute path for a file outside it (rehearsals in scratch folders)."""
    resolved = Path(path).resolve()
    try:
        return str(resolved.relative_to(C.ROOT)).replace("\\", "/")
    except ValueError:
        return str(resolved).replace("\\", "/")


def environment() -> dict:
    return {"python": sys.version.split()[0],
            **{pkg: metadata.version(pkg) for pkg in ("numpy", "scipy", "scikit-learn", "pandas", "matplotlib")}}


def code_hashes() -> dict[str, str]:
    return {rel(p): C.sha256_file(p) for p in sorted(CODE_ROOT.rglob("*"))
            if p.is_file() and p.suffix in (".py", ".js") and "__pycache__" not in p.parts}


def write(a) -> None:
    record = {
        "name": a.name, "written_utc": C.utc_now(),
        "protocol": {rel(p): C.sha256_file(p) for p in sorted(Path(a.protocol_dir).glob("*.md"))},
        "code": code_hashes(),
        "data": {rel(a.data_manifest): C.sha256_file(Path(a.data_manifest))},
        "handoff": {rel(C.HANDOFF / "SHA256SUMS.txt"): C.sha256_file(C.HANDOFF / "SHA256SUMS.txt")},
        "environment": environment(),
    }
    C.write_new_text(Path(a.out), json.dumps(record, indent=1) + "\n")
    print(f"{a.name}: {len(record['protocol'])} protocol files, {len(record['code'])} code files frozen")


def verify(a) -> None:
    record = json.loads(Path(a.freeze).read_text(encoding="utf-8"))
    problems = []
    for group in ("protocol", "data", "handoff"):
        for path, digest in record[group].items():
            if not (C.ROOT / path).is_file() or C.sha256_file(C.ROOT / path) != digest:
                problems.append(f"changed or missing: {path}")
    now = code_hashes()
    problems += [f"code changed: {p}" for p in record["code"] if p in now and now[p] != record["code"][p]]
    problems += [f"code removed: {p}" for p in record["code"] if p not in now]
    problems += [f"code added: {p}" for p in now if p not in record["code"]]
    current = environment()
    problems += [f"environment changed: {k} {v} -> {current.get(k)}" for k, v in record["environment"].items() if current.get(k) != v]
    print(json.dumps({"freeze": record["name"], "freeze_sha256": C.sha256_file(Path(a.freeze)), "problems": problems}, indent=1))
    sys.exit(0 if not problems else 1)


def model(a) -> None:
    selected = json.loads(Path(a.selected).read_text(encoding="utf-8"))
    record = {
        "name": a.name, "written_utc": C.utc_now(),
        "freeze": {rel(a.freeze): C.sha256_file(Path(a.freeze))},
        "selected": {rel(a.selected): C.sha256_file(Path(a.selected))},
        "tune_run_id": selected["run_id"], "penalty": selected["primary"]["penalty"], "window": selected["primary"]["window"],
        "inputs_kept": selected["primary"]["record"]["inputs"],
    }
    C.write_new_text(Path(a.out), json.dumps(record, indent=1) + "\n")
    print(f"{a.name}: penalty {record['penalty']}, window {record['window']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    w = sub.add_parser("write")
    w.add_argument("--name", required=True)
    w.add_argument("--protocol-dir", required=True)
    w.add_argument("--data-manifest", required=True)
    w.add_argument("--out", required=True)
    v = sub.add_parser("verify")
    v.add_argument("--freeze", required=True)
    m = sub.add_parser("model")
    m.add_argument("--name", required=True)
    m.add_argument("--freeze", required=True)
    m.add_argument("--selected", required=True)
    m.add_argument("--out", required=True)
    a = ap.parse_args()
    {"write": write, "verify": verify, "model": model}[a.mode](a)


if __name__ == "__main__":
    main()
