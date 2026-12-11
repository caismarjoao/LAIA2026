"""Previous-flight lookup service (src/inference/lookup.py). No Docker needed."""

import json

import numpy as np
import pandas as pd
import pytest

from src.data.load_data import load_config
from src.data.origin_delay_features import (
    add_origin_delay_features,
    add_origin_departure_features,
)
from src.data.previous_leg_features import add_previous_leg_features
from src.inference import lookup as lookup_module
from src.inference.lookup import (
    FlightLookup,
    build_fallback,
    build_store,
    refresh_store,
)

CONFIG = dict(load_config(lookup_module.DEFAULT_CONFIG))
CONFIG["lookup"] = {"years": [2024], "history": "same_day"}
START = pd.Timestamp("2024-03-01")
AIRPORTS = [10001, 10002, 10003, 10004, 10005]


def hhmm(minutes):
    return int((minutes // 60) % 24 * 100 + minutes % 60)


def flight(tail, origin, dest, dep_min, elapsed=90, arr_delay=0.0, **extra):
    """One BTS-style row; dep_min = scheduled departure in minutes since START."""
    dep = START + pd.Timedelta(minutes=dep_min)
    return {
        "FL_DATE": f"{dep:%Y-%m-%d}",
        "OP_UNIQUE_CARRIER": "AA",
        "OP_CARRIER_FL_NUM": 1000 + int(dep_min) % 9000,
        "TAIL_NUM": tail,
        "ORIGIN_AIRPORT_ID": origin,
        "DEST_AIRPORT_ID": dest,
        "CRS_DEP_TIME": hhmm(dep_min),
        "CRS_ARR_TIME": hhmm(dep_min + elapsed),
        "CRS_ELAPSED_TIME": elapsed,
        "ARR_DELAY": arr_delay,
        "DEP_DELAY": arr_delay / 2,
        "TAXI_OUT": 15.0,
        "ARR_DELAY_NEW": max(arr_delay, 0.0),
        "DISTANCE": 500.0,
        "CANCELLED": 0,
        "DIVERTED": 0,
        **extra,
    }


def synthetic_day_rows(seed=0, days=4, tails=30):
    """Aircraft chains over several days: each leg departs where the last one landed."""
    rng = np.random.default_rng(seed)
    rows = []
    for t in range(tails):
        where = int(rng.choice(AIRPORTS))
        clock = float(rng.integers(0, 120))
        while clock < days * 1440 - 200:
            dest = int(rng.choice([a for a in AIRPORTS if a != where]))
            elapsed = int(rng.integers(60, 240))
            rows.append(
                flight(
                    f"N{t}", where, dest, int(clock), elapsed, float(rng.normal(8, 30))
                )
            )
            clock += elapsed + rng.integers(40, 180)
            where = dest
    return pd.DataFrame(rows)


def write_raw(raw_dir, rows):
    year_dir = raw_dir / "2024"
    year_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(year_dir / "2024_03.csv", index=False)


@pytest.fixture
def store(tmp_path):
    def make(rows, config=None):
        write_raw(tmp_path / "raw", rows)
        build_store(tmp_path / "raw", tmp_path / "store", config or CONFIG)
        return FlightLookup.open(tmp_path / "store")

    return make


def test_store_files_are_read_without_partition_discovery(store, monkeypatch):
    """FL_DATE comes from the file, never from the "FL_DATE=<day>" folder name.

    pyarrow 21 (pinned in the API and training images) turns the folder name
    into a second FL_DATE column and fails to merge it with the file's one, so
    every read of the store must disable partition discovery.
    """
    lookup = store([flight("N1", 10001, 10002, 600), flight("N1", 10002, 10003, 900)])
    calls = []
    read_table = lookup_module.pq.read_table

    def spy(*args, **kwargs):
        calls.append(kwargs.get("partitioning", "hive"))
        return read_table(*args, **kwargs)

    monkeypatch.setattr(lookup_module.pq, "read_table", spy)
    lookup.features(pd.DataFrame([flight("N1", 10002, 10003, 900)]))

    assert calls and all(partitioning is None for partitioning in calls)


def test_build_store_partitions_by_day_and_cleans_like_training(tmp_path, store):
    rows = [
        flight("N1", 10001, 10002, 600),
        flight("N2", 10001, 10002, 700, CANCELLED=1),
        flight("N3", 10001, 10002, 1500, ARR_DELAY_NEW=None),  # dropped by clean_data
        flight("N4", 10001, 10002, 1500),
    ]
    lookup = store(rows)

    days = sorted(p.name for p in (tmp_path / "store").glob("FL_DATE=*"))
    assert days == ["FL_DATE=2024-03-01", "FL_DATE=2024-03-02"]
    manifest = json.loads((tmp_path / "store" / "manifest.json").read_text())
    assert manifest["rows_raw"] == 4 and manifest["rows"] == 2
    assert manifest["lead_minutes"] == CONFIG["prediction"]["lead_minutes"]
    assert lookup.params == manifest["params"]


def test_same_features_as_training_for_a_whole_day(store):
    """The lookup applies the training functions: no training/serving skew."""
    data = synthetic_day_rows()
    lookup = store(data)
    lead = CONFIG["prediction"]["lead_minutes"]
    # One flight per aircraft, all on the same day, as a batch to predict.
    batch = data[data["FL_DATE"] == "2024-03-03"].drop_duplicates("TAIL_NUM")
    # Training view of the same situation: the batch flights have no outcomes.
    unknown = data.copy()
    unknown.loc[batch.index, ["ARR_DELAY", "DEP_DELAY", "TAXI_OUT"]] = np.nan
    expected = add_previous_leg_features(
        unknown, lead_minutes=lead, **CONFIG["previous_leg"]
    )
    expected = add_origin_delay_features(
        expected, lead_minutes=lead, **CONFIG["origin_delays"]
    )
    expected = add_origin_departure_features(
        expected, lead_minutes=lead, **CONFIG["origin_departures"]
    ).loc[batch.index]

    result = lookup.features(batch.drop(columns=["ARR_DELAY", "DEP_DELAY", "TAXI_OUT"]))

    assert len(result) == len(batch) > 10
    assert list(result.columns) == lookup.feature_names
    for name in lookup.feature_names:
        np.testing.assert_allclose(
            result[name].to_numpy(float), expected[name].to_numpy(float), err_msg=name
        )


def training_view(rows: pd.DataFrame, batch) -> pd.DataFrame:
    """Training features of the batch: the training functions on every row, with
    the batch flights present (schedule) but without their outcomes."""
    unknown = rows.copy()
    unknown.loc[batch, ["ARR_DELAY", "DEP_DELAY", "TAXI_OUT"]] = np.nan
    lead = CONFIG["prediction"]["lead_minutes"]
    expected = add_previous_leg_features(
        unknown, lead_minutes=lead, **CONFIG["previous_leg"]
    )
    expected = add_origin_delay_features(
        expected, lead_minutes=lead, **CONFIG["origin_delays"]
    )
    return add_origin_departure_features(
        expected, lead_minutes=lead, **CONFIG["origin_departures"]
    ).loc[batch]


def assert_same_as_training(lookup, rows, batch):
    expected = training_view(rows, batch)
    query = rows.loc[batch].drop(columns=["ARR_DELAY", "DEP_DELAY", "TAXI_OUT"])
    result = lookup.features(query, fill_means=False)
    for name in lookup.feature_names:
        np.testing.assert_allclose(
            result[name].to_numpy(float), expected[name].to_numpy(float), err_msg=name
        )
    return result


def test_same_aircraft_twice_in_a_batch_as_in_training(store):
    """A whole day as one batch: an earlier leg of the same aircraft is in it too.

    The batch flights take their schedule (not their outcome) from the store, so
    the later leg sees a not-yet-arrived previous leg, as in training (#67).
    """
    data = synthetic_day_rows()
    lookup = store(data)
    batch = data.index[data["FL_DATE"] == "2024-03-03"]
    assert data.loc[batch, "TAIL_NUM"].duplicated().sum() > 10

    result = assert_same_as_training(lookup, data, batch)

    assert (result["PREV_LEG_STATUS"] == 2).sum() > 10  # NOT_ARRIVED, from the batch


def test_date_line_flights_dated_another_day(store):
    """GUM is a day ahead of HNL (#68): a previous leg can be dated two days before
    the flight, or the day after it, and the lookup must still read it."""
    gum, spn, hnl, lax = 12016, 14955, 12173, 12892
    rows = pd.DataFrame(
        [
            # HNL 12:00 on day 1 -> GUM 15:30 on day 2 (local times, 7.5 h).
            flight("N9", hnl, gum, 720, elapsed=450, CRS_ARR_TIME=1530, arr_delay=30.0),
            # N9's next leg, from GUM at 07:35 on day 3: previous leg dated day 1.
            flight("N9", gum, spn, 2 * 1440 + 455, elapsed=60),
            # GUM 08:00 on day 2 -> HNL 19:00 on day 1 (local times, 7 h).
            flight(
                "N8",
                gum,
                hnl,
                1440 + 480,
                elapsed=420,
                CRS_ARR_TIME=1900,
                arr_delay=100.0,
            ),
            # N8's next leg, from HNL at 23:00 on day 1: previous leg dated day 2.
            flight("N8", hnl, lax, 1380, elapsed=330),
        ]
    )
    lookup = store(rows)

    # One request each: together, their dates would cover each other's days.
    n9 = assert_same_as_training(lookup, rows, rows.index[[1]]).iloc[0]
    n8 = assert_same_as_training(lookup, rows, rows.index[[3]]).iloc[0]

    assert (n9["PREV_LEG_STATUS"], n9["PREV_ARR_DELAY"]) == (1, 30.0)
    assert (n8["PREV_LEG_STATUS"], n8["PREV_ARR_DELAY"]) == (1, 100.0)
    assert n8["ORIGIN_ARR_COUNT"] == 1  # N8 lands at HNL at 20:40


def test_flight_never_uses_its_own_outcome(store):
    """A flight that left early (inside its own window) must not count itself."""
    rows = [
        flight("N1", 10001, 10002, 600, arr_delay=-180.0),  # took off 08:45
        flight("N2", 10001, 10003, 450, arr_delay=100.0),  # DEP_DELAY 50, off 08:35
    ]
    lookup = store(rows)

    result = lookup.features(pd.DataFrame([rows[0]]))

    assert result["ORIGIN_DEP_COUNT"].iloc[0] == 1
    assert result["ORIGIN_DEP_DELAY_MEAN"].iloc[0] == 50.0  # N2 only, not N1's -90


def test_previous_days_policy_ignores_same_day_outcomes(store, tmp_path):
    wide = {**CONFIG, "origin_delays": {"window_hours": 3}}  # [23:00, 02:00)
    rows = [
        flight("N1", 10002, 10001, 1320, elapsed=120),  # dated day 1, lands 00:00 day 2
        flight("N9", 10002, 10001, 1485, elapsed=30),  # dated day 2, lands 01:15
        flight("N2", 10001, 10003, 1440 + 180),  # 03:00 on day 2, cutoff 02:00
    ]
    lookup = store(rows, wide)
    query = pd.DataFrame([rows[2]])
    strict = FlightLookup.open(tmp_path / "store", history="previous_days")

    assert lookup.features(query)["ORIGIN_ARR_COUNT"].iloc[0] == 2
    assert strict.features(query)["ORIGIN_ARR_COUNT"].iloc[0] == 1  # day 1 only


def test_no_data_falls_back_without_failing(store, tmp_path):
    store(synthetic_day_rows(days=2))
    (tmp_path / "store" / "fallback.json").write_text(
        json.dumps({"PREV_ARR_DELAY": 9.5, "ORIGIN_ARR_DELAY_MEAN": 7.0})
    )
    lookup = FlightLookup.open(tmp_path / "store")
    known = synthetic_day_rows(days=2).iloc[0]
    queries = pd.DataFrame(
        [
            {**known, "FL_DATE": "2030-01-01"},  # date outside the download
            {**known, "TAIL_NUM": "UNKNOWN", "ORIGIN_AIRPORT_ID": 99999},
            {"FL_DATE": None, "CRS_DEP_TIME": None, "TAIL_NUM": None},
            {"FL_DATE": "2024-03-01", "CRS_DEP_TIME": 800},  # almost no fields
        ]
    )

    result = lookup.features(queries)

    assert len(result) == 4
    for i in range(4):
        assert result["PREV_LEG_STATUS"].iloc[i] == 0
        assert result["ORIGIN_ARR_COUNT"].iloc[i] == 0
        assert result["PREV_ARR_DELAY"].iloc[i] == 9.5
        assert result["ORIGIN_ARR_DELAY_MEAN"].iloc[i] == 7.0
    assert lookup.last_stats["flights"] == 4


def test_days_of_months_with_different_column_types(tmp_path):
    """A month with a missing flight number is read as float; it must still join."""
    year_dir = tmp_path / "raw" / "2024"
    year_dir.mkdir(parents=True)
    march = [flight("N1", 10002, 10001, 30 * 1440 + 1380, arr_delay=30.0)]
    march.append({**flight("N7", 10003, 10004, 600), "OP_CARRIER_FL_NUM": None})
    pd.DataFrame(march).to_csv(year_dir / "2024_03.csv", index=False)
    april_flight = flight("N2", 10001, 10003, 31 * 1440 + 180)  # 03:00 on 1 April
    pd.DataFrame([april_flight]).to_csv(year_dir / "2024_04.csv", index=False)
    wide = {**CONFIG, "origin_delays": {"window_hours": 3}}
    build_store(tmp_path / "raw", tmp_path / "store", wide)

    result = FlightLookup.open(tmp_path / "store").features(
        pd.DataFrame([april_flight])
    )

    # N1 leaves 23:00 on 31 March, lands 01:00 on 1 April (30 min late),
    # before the 02:00 cutoff of N2.
    assert result["ORIGIN_ARR_COUNT"].iloc[0] == 1
    assert result["ORIGIN_ARR_DELAY_MEAN"].iloc[0] == 30.0


def test_order_is_preserved_in_a_mixed_batch(store):
    data = synthetic_day_rows()
    lookup = store(data)
    day = data[data["FL_DATE"] == "2024-03-03"].drop_duplicates("TAIL_NUM")
    queries = day.iloc[::-1].reset_index(drop=True)
    forward = lookup.features(day.reset_index(drop=True))
    backward = lookup.features(queries)

    pd.testing.assert_frame_equal(
        forward.iloc[::-1].reset_index(drop=True), backward, check_dtype=False
    )


def test_fallback_means_come_from_the_training_parquet(store, tmp_path):
    store(synthetic_day_rows(days=2))
    training = pd.DataFrame(
        {"PREV_ARR_DELAY": [10.0, 20.0], "ORIGIN_ARR_COUNT": [1, 2], "OTHER": [1, 2]}
    )
    training.to_parquet(tmp_path / "training.parquet")

    fallback = build_fallback(tmp_path / "store", tmp_path / "training.parquet")

    assert fallback == {
        "PREV_ARR_DELAY": 15.0
    }  # counts and other columns are not filled


def test_from_env_and_invalid_history(store, tmp_path, monkeypatch):
    store(synthetic_day_rows(days=2))
    monkeypatch.delenv("LOOKUP_STORE_PATH", raising=False)
    assert FlightLookup.from_env() is None

    monkeypatch.setenv("LOOKUP_STORE_PATH", str(tmp_path / "store"))
    monkeypatch.setenv("LOOKUP_HISTORY", "previous_days")
    assert FlightLookup.from_env().history == "previous_days"
    with pytest.raises(ValueError):
        FlightLookup.open(tmp_path / "store", history="whenever")


def test_benchmark_runs_on_the_store(store, tmp_path):
    store(synthetic_day_rows())

    report = lookup_module.benchmark(tmp_path / "store", batch=20, runs=2)

    assert report["batch"] == 20 and report["ms_median"] > 0


# ---------- refresh (Train workflow, #67) ----------


def training_parquet(tmp_path):
    path = tmp_path / "training.parquet"
    pd.DataFrame(
        {"PREV_ARR_DELAY": [10.0, 20.0], "ORIGIN_ARR_COUNT": [1, 2]}
    ).to_parquet(path)
    return path


def test_refresh_builds_once_then_does_nothing(tmp_path):
    write_raw(tmp_path / "raw", synthetic_day_rows(days=2))
    out, training = tmp_path / "store", training_parquet(tmp_path)

    assert refresh_store(tmp_path / "raw", out, CONFIG, training) == "rebuilt"
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["sources"] == [
        ["2024/2024_03.csv", (tmp_path / "raw" / "2024" / "2024_03.csv").stat().st_size]
    ]
    assert json.loads((out / "fallback.json").read_text()) == {"PREV_ARR_DELAY": 15.0}
    # Written next to the store and swapped in: nothing is left behind.
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "raw",
        "store",
        "training.parquet",
    ]

    assert refresh_store(tmp_path / "raw", out, CONFIG, training) == "unchanged"
    assert json.loads((out / "manifest.json").read_text()) == manifest


def test_refresh_rebuilds_when_the_parameters_or_the_files_change(tmp_path):
    write_raw(tmp_path / "raw", synthetic_day_rows(days=2))
    out = tmp_path / "store"
    refresh_store(tmp_path / "raw", out, CONFIG)

    other_rule = {**CONFIG, "lookup": {**CONFIG["lookup"], "history": "previous_days"}}
    assert refresh_store(tmp_path / "raw", out, other_rule) == "rebuilt"
    assert FlightLookup.open(out).history == "previous_days"

    other_window = {**other_rule, "origin_delays": {"window_hours": 3}}
    assert refresh_store(tmp_path / "raw", out, other_window) == "rebuilt"

    write_raw(tmp_path / "raw", synthetic_day_rows(seed=1, days=3))
    assert refresh_store(tmp_path / "raw", out, other_window) == "rebuilt"
    assert refresh_store(tmp_path / "raw", out, other_window) == "unchanged"


def test_refresh_adds_a_missing_fallback_without_rebuilding(tmp_path):
    write_raw(tmp_path / "raw", synthetic_day_rows(days=2))
    out = tmp_path / "store"
    refresh_store(tmp_path / "raw", out, CONFIG)
    built_at = json.loads((out / "manifest.json").read_text())["built_at"]

    status = refresh_store(tmp_path / "raw", out, CONFIG, training_parquet(tmp_path))

    assert status == "fallback" and (out / "fallback.json").exists()
    assert json.loads((out / "manifest.json").read_text())["built_at"] == built_at
