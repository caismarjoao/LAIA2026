"""Anti-leakage tests (Issue #68): no feature uses information unknown at prediction time.

The features from other flights (previous leg #55, recent arrivals/departures at
the origin #54) are checked through `add_other_flight_features`, with the
project configuration: the same path as training and the lookup service (#61).

The property tests build a synthetic network whose flights have known UTC times,
with time zones from UTC-11 to UTC+10 (Guam/Saipan, beyond the date line), then
write them as BTS does: local clock times, no time zone. An outcome is known for
flight f only if its event (landing, wheels-off) happened before f's cutoff
(scheduled departure - lead_minutes) in UTC. Unknown outcomes are changed and
f's features must not move; that oracle does not reuse the code's time handling.

Training data: the pipeline reads only the configured years and load_dataset
refuses any row from the evaluation period (FL_DATE >= 2024).
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.load_data import load_config
from src.data.origin_delay_features import (
    ORIGIN_DELAY_FEATURES,
    ORIGIN_DEPARTURE_FEATURES,
)
from src.data.preprocessing_pipeline import add_other_flight_features
from src.data.previous_leg_features import (
    ARRIVED,
    NO_PREVIOUS_LEG,
    PREVIOUS_LEG_FEATURES,
)
from src.models.train_model import EVALUATION_START, load_dataset

CONFIG = load_config(
    Path(__file__).resolve().parents[2]
    / "configs"
    / "datasets"
    / "bts_flights_config.yaml"
)
LEAD = CONFIG["prediction"]["lead_minutes"]
FEATURES = PREVIOUS_LEG_FEATURES + ORIGIN_DELAY_FEATURES + ORIGIN_DEPARTURE_FEATURES
OUTCOMES = ["ARR_DELAY", "DEP_DELAY", "TAXI_OUT"]
MINUTE = pd.Timedelta(minutes=1)

HNL, GUM, SPN = 12173, 12016, 14955  # BTS AIRPORT_IDs
# UTC offset in hours (BTS times are local and carry no time zone).
UTC_OFFSET = {
    10001: -4,  # Puerto Rico
    10002: -5,
    10003: -6,
    10004: -7,
    10005: -8,
    10006: -9,  # Alaska
    HNL: -10,
    10008: -11,  # Pago Pago
    GUM: 10,
    SPN: 10,
}


# ---------- Synthetic network with known UTC times ----------


def network(seed, tails=200, legs=10):
    """(BTS-like flights, true UTC departure/arrival). Aircraft fly chains of legs."""
    rng = np.random.default_rng(seed)
    airports = list(UTC_OFFSET)
    rows = []
    for t in range(tails):
        here = airports[rng.integers(len(airports))]
        dep = pd.Timestamp("2023-03-01") + int(rng.integers(0, 24 * 60)) * MINUTE
        for _ in range(legs):
            dest = [a for a in airports if a != here][rng.integers(len(airports) - 1)]
            minutes = int(rng.integers(40, 600))
            rows.append((f"N{t:03d}", here, dest, dep, dep + minutes * MINUTE, minutes))
            here, dep = dest, dep + (minutes + int(rng.integers(30, 300))) * MINUTE
    tail, origin, dest, dep_utc, arr_utc, minutes = map(list, zip(*rows, strict=True))
    local_dep = pd.Series(dep_utc) + pd.to_timedelta(
        pd.Series(origin).map(UTC_OFFSET), "h"
    )
    local_arr = pd.Series(arr_utc) + pd.to_timedelta(
        pd.Series(dest).map(UTC_OFFSET), "h"
    )
    n = len(rows)
    late = rng.random(n) < 0.3
    flights = pd.DataFrame(
        {
            "FL_DATE": local_dep.dt.strftime("%Y-%m-%d"),
            "TAIL_NUM": tail,
            "ORIGIN_AIRPORT_ID": origin,
            "DEST_AIRPORT_ID": dest,
            "CRS_DEP_TIME": local_dep.dt.hour * 100 + local_dep.dt.minute,
            "CRS_ARR_TIME": local_arr.dt.hour * 100 + local_arr.dt.minute,
            "CRS_ELAPSED_TIME": np.array(minutes, dtype="float64"),
            "ARR_DELAY": np.where(
                late, rng.integers(15, 400, n), rng.integers(-20, 15, n)
            ),
            "DEP_DELAY": np.where(
                late, rng.integers(15, 300, n), rng.integers(-10, 15, n)
            ),
            "TAXI_OUT": rng.integers(5, 40, n),
        }
    )
    return flights, pd.DataFrame({"dep": dep_utc, "arr": arr_utc})


def event_times(flights, truth):
    """UTC landing and wheels-off of every flight (the oracle, independent of the code)."""
    landed = truth["arr"] + flights["ARR_DELAY"] * MINUTE
    took_off = truth["dep"] + (flights["DEP_DELAY"] + flights["TAXI_OUT"]) * MINUTE
    return landed.to_numpy(), took_off.to_numpy()


def features(flights):
    return add_other_flight_features(flights, CONFIG)[FEATURES]


def assert_same_row(got, expected, f, flights):
    pd.testing.assert_series_equal(
        got.iloc[f],
        expected.iloc[f],
        check_names=False,
        obj=f"features of flight {f} ({flights.iloc[f].to_dict()})",
    )


# ---------- Properties ----------


def test_configuration_is_the_one_trained():
    """The tests run the production parameters, so they check what is trained."""
    assert LEAD == 30
    assert {"previous_leg", "origin_delays", "origin_departures"} <= set(CONFIG)


@pytest.mark.parametrize("seed", range(3))
def test_the_future_never_changes_any_feature(seed):
    """Sweep a time T over the network: changing every outcome that happens after T
    must leave unchanged ALL flights whose cutoff is <= T (each pass checks
    hundreds of flights, so rare cases such as the date line are reached)."""
    flights, truth = network(seed)
    base = features(flights)
    landed, took_off = event_times(flights, truth)
    cutoff = (truth["dep"] - LEAD * MINUTE).to_numpy()
    rng = np.random.default_rng(seed)
    checked = 0

    for t in np.quantile(cutoff, np.linspace(0.1, 0.9, 9)):
        changed = flights.copy()
        after = landed >= t  # delays only grow, so they stay after T
        changed.loc[after, "ARR_DELAY"] += rng.integers(1, 300, after.sum())
        after = took_off >= t
        changed.loc[after, "DEP_DELAY"] += rng.integers(1, 300, after.sum())
        changed.loc[after, "TAXI_OUT"] += rng.integers(1, 30, after.sum())
        got = features(changed)

        past = cutoff <= t
        diff = ~(got[past].eq(base[past]) | (got[past].isna() & base[past].isna()))
        leaked = flights[past][diff.any(axis=1).to_numpy()]
        assert leaked.empty, f"T={t}: features moved for\n{leaked.head()}"
        checked += past.sum()

    assert checked > 4 * len(flights)  # ~4.5 checks per flight


@pytest.mark.parametrize("seed", range(3))
def test_outcomes_unknown_at_the_cutoff_never_change_the_features(seed):
    """Changing what lands/takes off after the cutoff, or the flight's own outcomes,
    leaves the flight's features unchanged (different time zones, the date line,
    midnight crossings)."""
    flights, truth = network(seed)
    base = features(flights)
    landed, took_off = event_times(flights, truth)
    cutoff = (truth["dep"] - LEAD * MINUTE).to_numpy()
    rng = np.random.default_rng(1000 + seed)

    for f in rng.choice(len(flights), 40, replace=False):
        changed = flights.copy()
        after = landed >= cutoff[f]  # stays after the cutoff: delays only grow
        changed.loc[after, "ARR_DELAY"] += rng.integers(1, 300, after.sum())
        after = took_off >= cutoff[f]
        changed.loc[after, "DEP_DELAY"] += rng.integers(1, 300, after.sum())
        changed.loc[after, "TAXI_OUT"] += rng.integers(1, 30, after.sum())
        # Its own outcomes: anything, even leaving before its own cutoff.
        changed.loc[f, OUTCOMES] = [
            rng.integers(-60, 600),
            rng.integers(-90, 600),
            rng.integers(1, 60),
        ]
        assert_same_row(features(changed), base, f, flights)


def test_outcomes_known_at_the_cutoff_are_used():
    """Guard against a vacuous property: known outcomes do reach the features."""
    flights, truth = network(0)
    base = features(flights)
    landed, took_off = event_times(flights, truth)
    cutoff = (truth["dep"] - LEAD * MINUTE).to_numpy()
    families = {
        "previous_leg": PREVIOUS_LEG_FEATURES,
        "origin_delays": ORIGIN_DELAY_FEATURES,
        "origin_departures": ORIGIN_DEPARTURE_FEATURES,
    }
    moved = dict.fromkeys(families, 0)
    targets = np.random.default_rng(7).choice(len(flights), 40, replace=False)

    for f in targets:
        changed = flights.copy()
        before = (landed < cutoff[f]) & (np.arange(len(flights)) != f)
        changed.loc[before, "ARR_DELAY"] -= 1  # lands 1 min earlier: still known
        before = (took_off < cutoff[f]) & (np.arange(len(flights)) != f)
        changed.loc[before, "DEP_DELAY"] -= 1  # same wheels-off, other delay
        changed.loc[before, "TAXI_OUT"] += 1
        got = features(changed)
        for name, columns in families.items():
            row, ref = got.iloc[f][columns], base.iloc[f][columns]
            moved[name] += not row.equals(ref)

    assert all(count >= 5 for count in moved.values()), moved


# ---------- Time-zone edge cases ----------


def leg(tail, date, origin, dest, dep, arr, elapsed, arr_delay=0, dep_delay=0):
    return {
        "FL_DATE": date,
        "TAIL_NUM": tail,
        "ORIGIN_AIRPORT_ID": origin,
        "DEST_AIRPORT_ID": dest,
        "CRS_DEP_TIME": dep,
        "CRS_ARR_TIME": arr,
        "CRS_ELAPSED_TIME": elapsed,
        "ARR_DELAY": arr_delay,
        "DEP_DELAY": dep_delay,
        "TAXI_OUT": 15,
    }


def test_flight_crossing_the_date_line_westbound_lands_the_next_day():
    """HNL 15:10 (UTC-10) -> GUM 19:00 (UTC+10) lands on the NEXT local day.

    Placing it on the departure day would show its arrival delay to the GUM
    departures of that evening, a day before it lands.
    """
    flights = pd.DataFrame(
        [
            leg("N1", "2022-01-31", HNL, GUM, 1510, 1900, 470, arr_delay=30),
            leg("N2", "2022-01-31", GUM, SPN, 2100, 2145, 45),  # day before landing
            leg("N3", "2022-02-01", GUM, SPN, 2100, 2145, 45),  # landed 19:30
            leg("N1", "2022-02-01", GUM, SPN, 2130, 2215, 45),  # same aircraft
        ]
    )
    out = add_other_flight_features(flights, CONFIG)

    assert out.loc[1, "ORIGIN_ARR_COUNT"] == 0
    assert out.loc[2, "ORIGIN_ARR_COUNT"] == 1
    assert out.loc[2, "ORIGIN_ARR_DELAY_MEAN"] == 30
    assert out.loc[3, "PREV_LEG_STATUS"] == ARRIVED  # 19:30 < cutoff 20:30
    assert out.loc[3, "PREV_ARR_DELAY"] == 30
    assert out.loc[3, "PREV_SCHED_TURNAROUND"] == 150  # 19:00 -> 21:30


def test_flight_crossing_the_date_line_eastbound_lands_the_previous_day():
    """GUM 08:05 -> HNL 19:15 lands on the PREVIOUS local day (Jan 30 in Honolulu).

    The aircraft's next leg leaves HNL on Jan 30 at 21:00: local clocks alone
    would sort it before the GUM departure (Jan 31 08:05) and lose its previous leg.
    """
    flights = pd.DataFrame(
        [
            leg("N1", "2022-01-31", GUM, HNL, 805, 1915, 430, arr_delay=10),
            leg("N1", "2022-01-30", HNL, GUM, 2100, 55, 475),  # next leg, lands Feb 1
            leg("N2", "2022-01-30", HNL, 10008, 2100, 2330, 210),
        ]
    )
    out = add_other_flight_features(flights, CONFIG)

    assert out.loc[1, "PREV_LEG_STATUS"] == ARRIVED  # 19:25 < cutoff 20:00
    assert out.loc[1, "PREV_ARR_DELAY"] == 10
    assert out.loc[1, "PREV_SCHED_TURNAROUND"] == 105  # 19:15 -> 21:00
    assert out.loc[2, "ORIGIN_ARR_COUNT"] == 1
    assert out.loc[0, "PREV_LEG_STATUS"] == NO_PREVIOUS_LEG  # nothing before it


def test_inconsistent_schedule_is_never_used():
    """06:00 -> 07:00 between neighbouring time zones with CRS_ELAPSED_TIME 780
    (13 h instead of 2 h; such rows exist in BTS) implies a 12 h clock difference:
    the landing day cannot be trusted, so the landing is not used by any flight."""
    flights = pd.DataFrame(
        [
            leg("N1", "2023-11-25", 10003, 10004, 600, 700, 780, arr_delay=5),
            leg("N1", "2023-11-25", 10004, 10003, 900, 1200, 120),
            leg("N2", "2023-11-25", 10004, 10005, 830, 900, 90),
        ]
    )
    out = add_other_flight_features(flights, CONFIG)

    assert out.loc[1, "PREV_LEG_STATUS"] == NO_PREVIOUS_LEG
    assert out.loc[2, "ORIGIN_ARR_COUNT"] == 0


# ---------- Training data never comes from the evaluation period ----------


def test_project_config_reads_no_evaluation_year():
    years = CONFIG["dataset"]["years"]
    assert years and all(int(y) < int(EVALUATION_START[:4]) for y in years)


def training_parquet(tmp_path, dates):
    path = tmp_path / "bts.parquet"
    pd.DataFrame(
        {
            "FL_DATE": pd.to_datetime(dates),
            "CRS_DEP_TIME": 900.0,
            "DISTANCE": 500.0,
            "OP_UNIQUE_CARRIER": "AA",
            "TAIL_NUM": "N1",
            "ORIGIN_AIRPORT_ID": 10001,
            "DEST_AIRPORT_ID": 10002,
            "OP_CARRIER_FL_NUM": 1,
            "DELAY_CLASS": 0,
        }
    ).to_parquet(path, index=False)
    return path


def test_load_dataset_accepts_data_before_the_evaluation_period(tmp_path):
    df = load_dataset(training_parquet(tmp_path, ["2022-01-01", "2023-12-31"]))
    assert df["FL_DATE"].max() == "2023-12-31"


def test_load_dataset_refuses_rows_from_the_evaluation_period(tmp_path):
    with pytest.raises(ValueError, match=EVALUATION_START):
        load_dataset(training_parquet(tmp_path, ["2023-12-31", "2024-01-01"]))
