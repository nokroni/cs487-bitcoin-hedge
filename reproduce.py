"""Recompute the archived comparisons offline and fail if the results disagree.

From the repository root run: python -I -B reproduce.py
Use --out replay to keep a fresh set of outputs for inspection.
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "study"


def read_json(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_inputs():
    for log in ["baseline_freeze.json", "accounts/freeze.json", "controls/freeze.json"]:
        for name, expected in read_json(ARCHIVE / log)["sha256"].items():
            assert digest(ARCHIVE / name) == expected, f"Archived bytes changed: {name}"
    for name, expected in read_json(ARCHIVE / "data/snapshot.json")["sha256"].items():
        if name.startswith("results/") and name != "results/explorer.html":
            assert digest(ARCHIVE / "data" / name[8:]) == expected, name
    assert digest(ARCHIVE / "data/panels.json.gz") == digest(ARCHIVE / "analysis/inputs/panels.json.gz")


def compare_csv(new, archived):
    """Allow floating-point noise across Python and BLAS releases, never a different tick."""
    with new.open(encoding="utf-8-sig", newline="") as a, archived.open(encoding="utf-8-sig", newline="") as b:
        left, right = csv.reader(a), csv.reader(b)
        n = -1
        for n, (x, y) in enumerate(zip(left, right, strict=True)):
            for col, (got, ref) in enumerate(zip(x, y, strict=True)):
                if got == ref:
                    continue
                try:
                    match = math.isclose(float(got), float(ref), rel_tol=2e-10, abs_tol=2e-7)
                except ValueError:
                    match = False
                assert match, (new.name, n, col, got, ref)
    return n


def replay(out):
    from numpy import __version__ as numpy_version
    if not __debug__:
        raise SystemExit("Use Python with assertions enabled.")
    verify_inputs()
    print(f"Python {sys.version.split()[0]}, NumPy {numpy_version}. Archived inputs verified.", flush=True)
    out.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    tasks = []

    def run(script, *args):
        script = Path(script)
        print("  " + script.name, flush=True)
        cmd = [sys.executable, "-I", "-B", "-X", "utf8", str(script), *map(str, args)]
        proc = subprocess.run(cmd, env=env, cwd=out, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        (out / (script.stem + ".log")).write_bytes(proc.stdout)
        if proc.returncode:
            print(proc.stdout.decode("utf-8", errors="replace"))
            raise SystemExit(f"{script.name} failed with exit code {proc.returncode}.")
        tasks.append(script.name)

    print("1. Refit weekly ridge, form ranges and solve the signed-order problem.")
    for name in ("study", "boundaries", "verify"):
        run(ARCHIVE / "analysis" / (name + ".py"), "--out", out / "data")
    print("2. Calibrate the last-count and two-forecast intervals separately.")
    for name in ("calibrated_last", "check_calibrated_last"):
        run(ARCHIVE / (name + ".py"), "--out", out / "baseline")
    print("3. Fix the forecasts and compare client weights, half orders and no trade.")
    (out / "accounts").mkdir()
    for name, dest in [("account_compare", "accounts"), ("hedge_controls", "controls")]:
        for prefix in ("", "check_"):
            run(ARCHIVE / (prefix + name + ".py"), ARCHIVE, out / dest)

    print("4. Check the two propositions, cutoff examples and stress counterexamples.")
    # These historical checks write next to their input files. Run only in a temporary copy.
    with TemporaryDirectory() as folder:
        copy = Path(folder) / "study"
        shutil.copytree(ARCHIVE, copy)
        for name in ("make_evidence", "check_diagnostics", "make_calibrated_tables", "check_stress"):
            run(copy / (name + ".py"))
        for name in ("checks.json", "matched_checks.json", "stress_overlap.json"):
            shutil.copyfile(copy / "generated" / name, out / name)

    print("5. Match regenerated CSVs against the archived stages and check all reported totals.")
    matched = {}
    for folder in ["data", "baseline", "accounts", "controls"]:
        for ref in sorted((ARCHIVE / folder).glob("*.csv")):
            name = ref.relative_to(ARCHIVE)
            matched[name.as_posix()] = compare_csv(out / name, ref)
    market = read_json(out / "data/audit.json")
    calibrated = read_json(out / "baseline/audit.json")
    comparison = read_json(out / "accounts/account_verification.json")
    controls = read_json(out / "controls/verification.json")
    assert (market["signed_grid_orders"], market["future_scores"]) == (18120, 36240)
    assert (calibrated["weeks"], calibrated["signed_optima"], calibrated["calibration_rows"]) == (252, 9072, 13104)
    assert comparison["weekly_client_scores_checked"] == 6048
    assert controls["strict_zero_order_checks"] == 42 and controls["realized_client_scores_checked"] == 3024
    assert read_json(out / "stress_overlap.json")["signed_checks"] == 210
    summary = read_json(out / "controls/summary.json")
    with (out / "baseline/paired.csv").open(encoding="utf-8") as stream:
        paired, = [r for r in csv.DictReader(stream)
                   if (r["design"], r["rho"], r["period"], r["from_rule"], r["to_rule"], r["window"])
                   == ("one_eth", "1/7", "all", "L", "P", "risk")]
    assert [int(paired[k]) for k in ("changed", "lower", "ties", "higher")] == [28, 14, 224, 14]
    print(f"Matched {len(matched)} files. L to P: 14 lower, 224 tied, 14 higher.")
    print(f"Mean P minus L: {float(paired['difference']):+.3f} USD^2.")
    for key in ["zero", "equal", "half", "group"]:
        method = summary["methods"][key]
        print(f"{key:>7}  max {method['worst']:7.2f}   mean {method['average']:7.2f}")
    receipt = dict(python=sys.version.split()[0], numpy=numpy_version, scripts=tasks,
                   matched_csv_rows=matched, comparison=paired, outcomes=summary, checks=controls)
    (out / "verified.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print("All replay checks passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Save results to a new directory. Defaults to temporary storage.")
    options = parser.parse_args()
    if options.out:
        replay(options.out.resolve())
    else:
        with TemporaryDirectory() as scratch:
            replay(Path(scratch) / "results")
