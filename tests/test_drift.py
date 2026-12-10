import json

import numpy as np
import pandas as pd
import pytest

from src.monitoring import drift


def make_flights(n, seed, dep_shift=0, carriers=("AA", "DL", "WN", "UA")):
    rng = np.random.default_rng(seed)
    dates = pd.Timestamp("2023-01-01") + pd.to_timedelta(rng.integers(0, 180, n), "D")
    return pd.DataFrame(
        {
            "FL_DATE": dates.strftime("%Y-%m-%d"),
            "CRS_DEP_TIME": np.clip(rng.normal(1300, 400, n) + dep_shift, 0, 2359),
            "DISTANCE": rng.lognormal(6.5, 0.6, n),
            "OP_UNIQUE_CARRIER": rng.choice(list(carriers), n),
            "ORIGIN_AIRPORT_ID": rng.choice([10135, 10397, 11292, 12892], n),
            "DEST_AIRPORT_ID": rng.choice([10135, 10397, 11292, 12892], n),
            "TAIL_NUM": rng.choice([f"N{i}AA" for i in range(200)], n),
            "OP_CARRIER_FL_NUM": rng.integers(1, 300, n),
        }
    )


@pytest.fixture(scope="module")
def reference():
    return drift.build_reference(make_flights(20_000, seed=0))


def test_same_distribution_is_ok(reference):
    report = drift.compare(reference, make_flights(5_000, seed=1))

    assert report["status"] == "ok"
    assert all(f["psi"] < drift.PSI_WARN for f in report["features"].values())


def test_shifted_departure_time_alerts(reference):
    report = drift.compare(reference, make_flights(5_000, seed=1, dep_shift=500))

    dep = report["features"]["CRS_DEP_TIME"]
    assert dep["status"] == "alert" and dep["psi"] > drift.PSI_ALERT
    assert dep["ks_statistic"] > 0.3
    assert report["status"] == "alert"


def test_carrier_mix_change_alerts(reference):
    report = drift.compare(reference, make_flights(5_000, seed=1, carriers=("AA",)))

    assert report["features"]["OP_UNIQUE_CARRIER"]["status"] == "alert"


def test_unseen_categories_share(reference):
    current = make_flights(5_000, seed=1)
    current.loc[current.index[:1_000], "ORIGIN_AIRPORT_ID"] = 99999

    origin = drift.compare(reference, current)["features"]["ORIGIN_AIRPORT_ID"]
    assert origin["unseen_share"] == pytest.approx(0.2)
    assert origin["status"] == "alert"


def test_logged_value_formats_match_training(reference):
    """IDs logged as text or float (column with nulls) and BTS-style dates are not 'unseen'."""
    current = make_flights(5_000, seed=1)
    current["ORIGIN_AIRPORT_ID"] = current["ORIGIN_AIRPORT_ID"].astype(str)
    current["DEST_AIRPORT_ID"] = current["DEST_AIRPORT_ID"].astype(float)
    current.loc[current.index[:10], "DEST_AIRPORT_ID"] = np.nan
    dates = pd.to_datetime(current["FL_DATE"])
    current["FL_DATE"] = [f"{d.month}/{d.day}/{d.year} 12:00:00 AM" for d in dates]

    features = drift.compare(reference, current)["features"]
    assert features["ORIGIN_AIRPORT_ID"]["unseen_share"] == 0
    assert features["DEST_AIRPORT_ID"]["unseen_share"] == 0
    assert features["DAY_OF_WEEK"]["missing_share"] == 0


def test_missing_values_are_reported(reference):
    current = make_flights(5_000, seed=1)
    current.loc[current.index[:1_500], "TAIL_NUM"] = None
    current.loc[current.index[:500], "DISTANCE"] = np.nan

    features = drift.compare(reference, current)["features"]
    assert features["TAIL_NUM"]["missing_share"] == pytest.approx(0.3)
    assert features["DISTANCE"]["missing_share"] == pytest.approx(0.1)


def test_small_window_is_not_scored(reference):
    report = drift.compare(reference, make_flights(drift.MIN_WINDOW_SIZE - 1, seed=1))
    assert report["status"] == "insufficient_data"


def test_cli_compare_with_saved_reference(reference, tmp_path):
    ref_path, current_path, out = (
        tmp_path / "ref.json",
        tmp_path / "window.csv",
        tmp_path / "report.json",
    )
    drift.save_reference(reference, ref_path)
    make_flights(2_000, seed=1, dep_shift=500).to_csv(current_path, index=False)

    drift.main(
        [
            "compare",
            "--current",
            str(current_path),
            "--reference",
            str(ref_path),
            "--out",
            str(out),
        ]
    )

    assert json.loads(out.read_text())["status"] == "alert"
