"""Report evidence scripts (#97): same data path as training and the leaderboard metric."""

import numpy as np
import pandas as pd
import pytest

from scripts.leaderboard_evidence import (
    _codes,
    _macro_f1_codes,
    bootstrap_ci,
    daily,
    encode,
    paired_diff_ci,
    pooled,
    window_check,
)
from scripts.rescore_versions import CONFIG_PATH, read_raw
from src.data.load_data import load_config
from src.monitoring.performance import LABELS, classification_metrics

PREZIP_HEADER = [
    "FlightDate", "Reporting_Airline", "Tail_Number", "Flight_Number_Reporting_Airline",
    "OriginAirportID", "DestAirportID", "CRSDepTime", "Distance", "Cancelled", "Diverted",
    "ArrDelayMinutes", "DepDelay",
]  # fmt: skip


def _raw_rows():
    # date, carrier, tail, number, origin, dest, dep, distance, cancelled, diverted,
    # arrival delay, departure delay (an outcome: must not reach the model input)
    return [
        ["2024-02-29", "aa", "N1", 10, 1, 2, 1335, 300.0, 0, 0, 14.0, 5.0],
        ["2024-02-29", "AA", "N2", 11, 1, 2, 1400, 300.0, 0, 0, 15.0, 5.0],
        ["2024-02-29", "AA", "N3", 12, 1, 2, 1500, 300.0, 0, 0, 59.0, 5.0],
        ["2024-02-29", "AA", "N4", 13, 1, 2, 1600, 300.0, 0, 0, 60.0, 5.0],
        ["2024-02-29", "AA", "N5", 14, 1, 2, 1700, 300.0, 1, 0, None, 5.0],  # cancelled
        ["2024-02-29", "AA", "N6", 15, 1, 2, 1800, 300.0, 0, 1, None, 5.0],  # diverted
        [
            "2024-02-29",
            "AA",
            None,
            16,
            1,
            2,
            1900,
            300.0,
            0,
            0,
            0.0,
            5.0,
        ],  # no tail number
    ]


@pytest.mark.parametrize("header_style", ["prezip", "pipeline"])
def test_read_raw_matches_the_training_selection_and_target(tmp_path, header_style):
    config = load_config(CONFIG_PATH)
    header = PREZIP_HEADER
    if header_style == "pipeline":
        header = [config["source"]["columns"].get(h, h) for h in PREZIP_HEADER]
    path = tmp_path / "2024_02.csv"
    pd.DataFrame(_raw_rows(), columns=header).to_csv(path, index=False)

    df = read_raw(path, config)

    # cancelled, diverted and incomplete rows are dropped, as clean_data does
    assert list(df["OP_CARRIER_FL_NUM"]) == [10, 11, 12, 13]
    # class limits of the dataset config: <=14, 15-59, >=60
    assert list(df["label"]) == [
        "on_time",
        "moderate_delay",
        "moderate_delay",
        "severe_delay",
    ]
    assert set(df["FL_DATE"]) == {"2024-02-29"}
    assert "DEP_DELAY" not in df.columns  # outcomes never reach the model input


def test_fast_macro_f1_is_the_leaderboard_metric():
    rng = np.random.default_rng(1)
    y = rng.choice(LABELS, 3000, p=[0.8, 0.14, 0.06])
    p = rng.choice(LABELS, 3000)
    expected = classification_metrics(y, p)["macro_f1"]
    assert _macro_f1_codes(_codes(y), _codes(p)) == pytest.approx(expected, abs=1e-12)
    # a class missing from both the labels and the predictions counts as F1 = 0
    only_on_time = np.array(["on_time"] * 10)
    assert _macro_f1_codes(_codes(only_on_time), _codes(only_on_time)) == pytest.approx(
        1 / 3
    )


def test_bootstrap_intervals():
    rng = np.random.default_rng(2)
    y = rng.choice(LABELS, 2000, p=[0.8, 0.14, 0.06])
    p = np.where(rng.random(2000) < 0.5, y, rng.choice(LABELS, 2000))
    lo, hi = bootstrap_ci(y, p, n_boot=200)
    assert lo < classification_metrics(y, p)["macro_f1"] < hi
    diff, dlo, dhi = paired_diff_ci(y, p, p, n_boot=50)
    assert diff == dlo == dhi == 0


def _coded_days():
    rows = []
    for day, good in [("2023-07-01", 1.0), ("2023-07-02", 0.6), ("2024-02-29", 0.8)]:
        for i in range(200):
            label = LABELS[i % 3]
            pred = label if i < 200 * good else "on_time"
            rows.append({"FL_DATE": day, "CRS_DEP_TIME": 600 + i, "label": label,
                         "pred_vA": pred})  # fmt: skip
    return encode(pd.DataFrame(rows))


def test_daily_pooled_and_window_check():
    coded = _coded_days()
    days = daily(coded)
    assert len(days) == 3
    assert days.loc[0, "macro_f1_vA"] == pytest.approx(1.0)
    assert (
        days.loc[0, "macro_f1_vA"]
        > days.loc[2, "macro_f1_vA"]
        > days.loc[1, "macro_f1_vA"]
    )
    periods = pooled(coded)
    assert list(periods["period"]) == ["test 2023-07..12", "2024"]
    check, _ = window_check(coded, "2024-02-29", 600, 799)
    row = check.iloc[0]
    assert row["test_days"] == 2
    # the 2024 day is between the two test days: half of them are lower
    assert row["share_of_test_days_below"] == pytest.approx(0.5)
