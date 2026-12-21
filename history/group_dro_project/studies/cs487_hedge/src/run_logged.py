"""Run one step of a data run and record its start and end in the run log.

Usage:
    python -I -B run_logged.py --data-dir <dir> --run-id <id> --step <name> -- <command ...>
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I drops the script folder
import common as C  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True, type=Path)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--step", required=True)
    ap.add_argument("command", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    command = a.command[1:] if a.command[:1] == ["--"] else a.command
    log = a.data_dir / "RUN_LOG.jsonl"
    first = json.loads(log.read_text(encoding="utf-8").splitlines()[0])
    assert first["run_id"] == a.run_id, "this folder belongs to another run"
    C.append_jsonl(log, {"run_id": a.run_id, "utc": C.utc_now(), "step": a.step, "state": "running", "command": command})
    code = subprocess.run(command).returncode
    C.append_jsonl(log, {"run_id": a.run_id, "utc": C.utc_now(), "step": a.step,
                         "state": "completed" if code == 0 else "failed", "exit_code": code})
    sys.exit(code)


if __name__ == "__main__":
    main()
