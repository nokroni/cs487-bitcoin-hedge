"""Inputs, standardization, ridge fit, selection and window baselines (protocol section 4)."""
from __future__ import annotations

import csv
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I drops the script folder
import common as C  # noqa: E402

INPUTS = ("x_last_count", "x_change", "x_age_days", "x_ret7d", "x_vol_hourly")  # M2 order
POSITION_INPUTS = INPUTS[:3]  # S8
PENALTIES = (0.001, 0.01, 0.1, 1.0)
WINDOWS = (1, 2, 4, 8)


def check_model_freeze(model_freeze) -> dict:
    """The test split opens only with a model-freeze record whose pinned selection file is unchanged (M1)."""
    assert model_freeze is not None and Path(model_freeze).is_file(), "test rows are locked until the model freeze exists"
    record = json.loads(Path(model_freeze).read_text(encoding="utf-8"))
    assert str(record.get("name", "")).startswith("MODEL_FREEZE") and record.get("selected"), "not a model-freeze record"
    for path, digest in record["selected"].items():
        file = Path(path) if Path(path).is_absolute() else C.ROOT / path
        assert file.is_file() and C.sha256_file(file) == digest, "the selection file changed after the model freeze"
    return record


def load_weeks(weeks_csv: Path, splits, model_freeze=None, eligible_only: bool = True) -> list[dict]:
    """Weeks of the requested splits, in calendar order. Rows of other splits are dropped as they are read."""
    splits = tuple(splits)
    assert splits and set(splits) <= {"train", "validation", "test"}
    if "test" in splits:
        check_model_freeze(model_freeze)
    with open(weeks_csv, encoding="utf-8", newline="") as f:
        return [r for r in csv.DictReader(f) if r["split"] in splits and (r["eligible"] == "1" or not eligible_only)]


def arrays(rows: list[dict], inputs=INPUTS):
    """Input matrix, last public count and label, as floats."""
    x = np.array([[float(r[c]) for c in inputs] for r in rows], dtype=float)
    last = np.array([float(r["x_last_count"]) for r in rows])
    label = np.array([float(r["label_net"]) for r in rows])
    return x, last, label


def ridge_fit(z: np.ndarray, target: np.ndarray, penalty: float):
    """Minimize mean squared error plus penalty times the squared weights, intercept unpenalized (M3)."""
    n = len(target)
    z_mean, t_mean = z.mean(axis=0), target.mean()
    zc, tc = z - z_mean, target - t_mean
    weights = np.linalg.solve(zc.T @ zc / n + penalty * np.eye(z.shape[1]), zc.T @ tc / n)
    return float(t_mean - weights @ z_mean), weights


def fit_record(rows: list[dict], inputs, penalty: float) -> dict:
    """Standardize on these rows (mean, population standard deviation), drop constant inputs, fit ridge (M2, M3)."""
    x, last, label = arrays(rows, inputs)
    mean, std = x.mean(axis=0), x.std(axis=0)
    kept = [name for name, s in zip(inputs, std) if s > 0]
    keep = std > 0
    z = (x[:, keep] - mean[keep]) / std[keep]
    intercept, weights = ridge_fit(z, label - last, penalty)
    return {
        "inputs": kept, "dropped": [n for n in inputs if n not in kept], "penalty": penalty, "fit_weeks": len(rows),
        "scaler_mean": {n: float(m) for n, m, k in zip(inputs, mean, keep) if k},
        "scaler_std": {n: float(s) for n, s, k in zip(inputs, std, keep) if k},
        "z_min": {n: float(v) for n, v in zip(kept, z.min(axis=0))}, "z_max": {n: float(v) for n, v in zip(kept, z.max(axis=0))},
        "intercept": intercept, "weights": {n: float(w) for n, w in zip(kept, weights)},
    }


def standardized(record: dict, rows: list[dict], clip: bool = False) -> np.ndarray:
    names = record["inputs"]
    x = np.array([[float(r[c]) for c in names] for r in rows], dtype=float)
    z = (x - np.array([record["scaler_mean"][n] for n in names])) / np.array([record["scaler_std"][n] for n in names])
    if clip:  # S14: keep each standardized input inside the range seen when fitting
        z = np.clip(z, [record["z_min"][n] for n in names], [record["z_max"][n] for n in names])
    return z


def apply(record: dict, rows: list[dict], clip: bool = False) -> np.ndarray:
    """Estimated count: last public count plus intercept plus weights times standardized inputs."""
    last = np.array([float(r["x_last_count"]) for r in rows])
    return last + record["intercept"] + standardized(record, rows, clip) @ np.array([record["weights"][n] for n in record["inputs"]])


def window_estimate(rows: list[dict], k: int) -> np.ndarray:
    """Mean of the k most recent public counts (M4)."""
    column = "x_last_count" if k == 1 else f"avg_last{k}"
    return np.array([float(r[column]) for r in rows])


def labels(rows: list[dict]) -> np.ndarray:
    return np.array([float(r["label_net"]) for r in rows])


def mse(estimate: np.ndarray, label: np.ndarray) -> float:
    return float(np.mean((estimate - label) ** 2))


def fit_and_select(train: list[dict], validation: list[dict], inputs) -> dict:
    """Fit on training weeks for each penalty and select by validation error; an exact tie goes to the larger penalty (M5)."""
    by_penalty = {}
    for penalty in PENALTIES:
        record = fit_record(train, inputs, penalty)
        by_penalty[penalty] = {"record": record, "train_mse": mse(apply(record, train), labels(train)),
                               "validation_mse": mse(apply(record, validation), labels(validation))}
    best = min(PENALTIES, key=lambda p: (by_penalty[p]["validation_mse"], -p))
    tie = sum(by_penalty[p]["validation_mse"] == by_penalty[best]["validation_mse"] for p in PENALTIES) > 1
    return {"penalty": best, "selected_by_tie_rule": bool(tie), "record": by_penalty[best]["record"],
            "by_penalty": {str(p): {"train_mse": v["train_mse"], "validation_mse": v["validation_mse"],
                                    "intercept": v["record"]["intercept"], "weights": v["record"]["weights"]}
                           for p, v in by_penalty.items()}}


def select_window(train: list[dict], validation: list[dict]) -> dict:
    """Validation error of each window mean; an exact tie goes to the smaller window (M5)."""
    by_k = {k: {"train_mse": mse(window_estimate(train, k), labels(train)),
                "validation_mse": mse(window_estimate(validation, k), labels(validation))} for k in WINDOWS}
    best = min(WINDOWS, key=lambda k: (by_k[k]["validation_mse"], k))
    tie = sum(by_k[k]["validation_mse"] == by_k[best]["validation_mse"] for k in WINDOWS) > 1
    return {"window": best, "selected_by_tie_rule": bool(tie), "by_k": {str(k): v for k, v in by_k.items()}}


def load_positions(cftc_json: Path, through: str):
    """Report dates in order and the net count of each report, for reports dated `through` or earlier.

    Later reports are discarded as the file is read, so a run before the model
    freeze keeps no count that its weeks could not have seen.
    """
    net = {}
    for r in json.loads(Path(cftc_json).read_bytes()):
        day = r["report_date_as_yyyy_mm_dd"][:10]
        if day <= through:
            net[day] = int(r["lev_money_positions_long"]) - int(r["lev_money_positions_short"])
    return sorted(net), net


def delay_rows(rows: list[dict], report_dates: list[str], net: dict) -> list[dict]:
    """S9: the same weeks with the newest public report withheld from every method.

    Reports are released in report-date order, so the public reports at a
    decision are a prefix of the list and the remaining ones end one earlier.
    """
    index = {d: i for i, d in enumerate(report_dates)}
    out = []
    for r in rows:
        i = index[r["public_report_date"]] - 1
        decision_day = dt.date.fromisoformat(r["decision_utc"][:10])
        new = dict(r)
        new["public_report_date"] = report_dates[i]
        new["x_last_count"] = str(net[report_dates[i]])
        new["x_change"] = str(net[report_dates[i]] - net[report_dates[i - 1]])
        new["x_age_days"] = str((decision_day - dt.date.fromisoformat(report_dates[i])).days)
        for k in (2, 4, 8):
            new[f"avg_last{k}"] = repr(float(np.mean([net[d] for d in report_dates[i - k + 1: i + 1]])))
        out.append(new)
    return out
