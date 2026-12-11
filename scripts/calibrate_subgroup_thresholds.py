"""Calibrate the local-degradation thresholds of src/monitoring/subgroups.py (#71).

Measures how much the local degradation of a group varies when nothing is
degraded, so the thresholds sit above the natural noise:

  local_degradation = (ref_group - f1_group_window) - (ref_all - f1_all_window)

- model: the production config (configs/models.yaml), trained before SPLIT_DATE;
- reference: Jul-Sep 2023 (all flights; groups with >= 1000 flights);
- windows: each day of Oct-Dec 2023, a different period, as in production;
- each group-day subsampled to n labelled flights (the live volume is unknown);
- macro-F1 over the 3 classes with zero_division=0, as performance.py.

Usage (needs data/processed/bts.parquet):
  python -m scripts.calibrate_subgroup_thresholds [--out reports/calibration]
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.clean_data import input_features
from src.models.model_factory import (
    build_pipeline,
    get_model_params,
    load_models_config,
)
from src.models.split import DEFAULT_SPLIT_DATE, temporal_date_split
from src.models.train_model import RANDOM_STATE, load_dataset

N_LEVELS = [100, 200, 500, 1000, 2000]
DRAWS = 3
TRAIN_FRACTION = 0.2
REFERENCE_END = "2023-10-01"
GROUPS = {"carrier": "OP_UNIQUE_CARRIER", "origin": "ORIGIN_AIRPORT_ID"}


def macro_f1(y_true, y_pred) -> float:
    """= f1_score(labels=[0, 1, 2], average='macro', zero_division=0), vectorised."""
    cm = np.bincount(y_true * 3 + y_pred, minlength=9).reshape(3, 3)
    tp = np.diag(cm)
    denom = 2 * tp + (cm.sum(0) - tp) + (cm.sum(1) - tp)
    return float(np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0).mean())


def predictions(data: Path) -> pd.DataFrame:
    df = load_dataset(data)
    train, test, _ = temporal_date_split(df, split_date=DEFAULT_SPLIT_DATE)
    train = train.sample(frac=TRAIN_FRACTION, random_state=RANDOM_STATE)
    config = load_models_config()
    model = config["default_model"]
    pipe = build_pipeline(model, get_model_params(config, model))
    pipe.fit(train[input_features], train["DELAY_CLASS"])
    return test.assign(pred=pipe.predict(test[input_features]))


def calibrate(test: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    date = pd.to_datetime(test["FL_DATE"])
    ref_mask = (date < REFERENCE_END).to_numpy()
    ref_part = test[ref_mask]
    win = test[~ref_mask].assign(day=date[~ref_mask].dt.strftime("%Y-%m-%d"))
    ref_all = macro_f1(ref_part["DELAY_CLASS"].to_numpy(), ref_part["pred"].to_numpy())
    f1_all_day = {
        day: macro_f1(g["DELAY_CLASS"].to_numpy(), g["pred"].to_numpy())
        for day, g in win.groupby("day")
    }
    rows = []
    for kind, col in GROUPS.items():
        sizes = ref_part.groupby(col).size()
        ref = {
            key: macro_f1(g["DELAY_CLASS"].to_numpy(), g["pred"].to_numpy())
            for key, g in ref_part.groupby(col)
            if sizes[key] >= 1000
        }
        for (group, day), g in win[win[col].isin(list(ref))].groupby([col, "day"]):
            y, p = g["DELAY_CLASS"].to_numpy(), g["pred"].to_numpy()
            for n in N_LEVELS:
                if len(g) < n:
                    break
                for _ in range(DRAWS):
                    idx = rng.choice(len(g), n, replace=False)
                    f1 = macro_f1(y[idx], p[idx])
                    degradation = (ref[group] - f1) - (ref_all - f1_all_day[day])
                    rows.append((kind, group, day, n, degradation))
    return pd.DataFrame(
        rows, columns=["kind", "group", "day", "n", "local_degradation"]
    )


def summarize(rows: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (kind, n), g in rows.groupby(["kind", "n"]):
        d = g["local_degradation"]
        out.append(
            {
                "kind": kind,
                "n": n,
                "group_days": len(g) // DRAWS,
                "groups": g["group"].nunique(),
                "std": d.std(),
                "p95": d.quantile(0.95),
                "p99": d.quantile(0.99),
                **{f"false_alarms_{t}": (d >= t).mean() for t in (0.05, 0.10, 0.15)},
            }
        )
    return pd.DataFrame(out)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", default="data/processed/bts.parquet")
    parser.add_argument("--out", default="reports/calibration")
    args = parser.parse_args(argv)
    start = time.perf_counter()
    rows = calibrate(predictions(Path(args.data)), np.random.default_rng(0))
    summary = summarize(rows)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows.to_csv(out / "subgroup_calibration_rows.csv", index=False)
    summary.to_csv(out / "subgroup_calibration.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(summary.round(4).to_string(index=False))
    print(f"{time.perf_counter() - start:.0f}s -> {out}")


if __name__ == "__main__":
    main()
