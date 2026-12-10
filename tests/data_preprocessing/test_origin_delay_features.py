import numpy as np
import pandas as pd
import pytest

from src.data.origin_delay_features import (
    ORIGIN_DELAY_FEATURES,
    _range_max,
    add_origin_delay_features,
)

ORIGIN = 10


def flight(origin, dest, dep, arr, elapsed, delay, date="2023-03-10"):
    return {
        "FL_DATE": date,
        "ORIGIN_AIRPORT_ID": origin,
        "DEST_AIRPORT_ID": dest,
        "CRS_DEP_TIME": dep,
        "CRS_ARR_TIME": arr,
        "CRS_ELAPSED_TIME": elapsed,
        "ARR_DELAY": delay,
    }


def features(rows, **kwargs):
    kwargs = {"lead_minutes": 0, "window_hours": 2, **kwargs}
    return add_origin_delay_features(pd.DataFrame(rows), **kwargs)


def current():
    return flight(ORIGIN, 99, 1200, 1400, 120, 0)  # departs ORIGIN at 12:00


def test_aggregates_arrivals_landed_at_origin_in_the_window():
    rows = [
        current(),
        flight(1, ORIGIN, 900, 1030, 90, 10),  # lands 10:40
        flight(2, ORIGIN, 900, 1100, 120, 40),  # lands 11:40
        flight(3, ORIGIN, 600, 700, 60, 5),  # lands 07:05 -> before the window
    ]
    row = features(rows).iloc[0]
    assert row["ORIGIN_ARR_COUNT"] == 2
    assert row["ORIGIN_ARR_DELAY_MEAN"] == 25
    assert row["ORIGIN_ARR_DELAY_MAX"] == 40
    assert row["ORIGIN_ARR_DELAYED_SHARE"] == 0.5


def test_only_arrivals_at_origin_and_landed_before_cutoff_are_used():
    rows = [
        current(),
        flight(
            1, ORIGIN, 900, 1100, 120, 90
        ),  # scheduled 11:00, lands 12:30 -> unknown at 12:00
        flight(1, 7, 900, 1100, 120, 30),  # lands at another airport
        flight(
            ORIGIN, 7, 1000, 1100, 60, 30
        ),  # a departure from ORIGIN, not an arrival
        flight(1, ORIGIN, 1000, 1130, 90, 0),  # lands 11:30 -> counted
    ]
    row = features(rows).iloc[0]
    assert row["ORIGIN_ARR_COUNT"] == 1
    assert row["ORIGIN_ARR_DELAY_MAX"] == 0


def test_outcomes_after_the_cutoff_never_change_the_features():
    rows = [
        current(),
        flight(1, ORIGIN, 900, 1100, 120, 90),
        flight(1, ORIGIN, 1000, 1130, 90, 0),
    ]
    base = features(rows).iloc[0][ORIGIN_DELAY_FEATURES]
    rows[0]["ARR_DELAY"] = 500  # the flight's own outcome
    rows[1]["ARR_DELAY"] = 300  # lands even later
    pd.testing.assert_series_equal(base, features(rows).iloc[0][ORIGIN_DELAY_FEATURES])


def test_no_recent_arrivals_gives_zero_count_and_missing_aggregates():
    row = features([current(), flight(1, ORIGIN, 600, 700, 60, 5)]).iloc[0]
    assert row["ORIGIN_ARR_COUNT"] == 0
    assert np.isnan(row["ORIGIN_ARR_DELAY_MEAN"])
    assert np.isnan(row["ORIGIN_ARR_DELAYED_SHARE"])


def test_lead_time_moves_the_window_earlier():
    rows = [current(), flight(1, ORIGIN, 900, 1100, 120, 40)]  # lands 11:40
    assert features(rows).iloc[0]["ORIGIN_ARR_COUNT"] == 1
    assert (
        features(rows, lead_minutes=60).iloc[0]["ORIGIN_ARR_COUNT"] == 0
    )  # known only until 11:00


def test_arrival_after_midnight_is_on_the_next_day():
    rows = [
        flight(
            ORIGIN, 99, 30, 230, 120, 0, date="2023-03-11"
        ),  # departs 00:30 on the 11th
        # departs 22:30 on the 10th, 150 min with +1 h time zone -> lands 02:00 on the 11th... after 00:30
        flight(1, ORIGIN, 2230, 200, 150, 0, date="2023-03-10"),
        # departs 21:00 on the 10th, lands 00:10 on the 11th -> counted
        flight(2, ORIGIN, 2100, 10, 130, 0, date="2023-03-10"),
    ]
    assert features(rows).iloc[0]["ORIGIN_ARR_COUNT"] == 1


def test_rows_without_outcome_get_features_but_are_not_arrivals():
    rows = [current(), flight(1, ORIGIN, 900, 1100, 120, 40)]
    df = pd.DataFrame(rows)
    df.loc[1, "ARR_DELAY"] = np.nan
    assert (
        add_origin_delay_features(df, lead_minutes=0).iloc[0]["ORIGIN_ARR_COUNT"] == 0
    )

    no_column = pd.DataFrame(rows).drop(columns="ARR_DELAY")
    assert (
        add_origin_delay_features(no_column, lead_minutes=0)["ORIGIN_ARR_COUNT"]
        .eq(0)
        .all()
    )


def test_row_order_and_index_are_preserved():
    rows = [flight(1, ORIGIN, 900, 1100, 120, 40), current()]
    df = pd.DataFrame(rows, index=[7, 3])
    out = add_origin_delay_features(df, lead_minutes=0)
    assert list(out.index) == [7, 3]
    assert out.loc[3, "ORIGIN_ARR_COUNT"] == 1


@pytest.mark.parametrize("seed", [0, 1])
def test_range_max_matches_brute_force(seed):
    rng = np.random.default_rng(seed)
    values = rng.normal(size=200)
    lo = rng.integers(0, 200, 500)
    hi = np.minimum(lo + rng.integers(0, 60, 500), 200)
    expected = [values[a:b].max() if b > a else np.nan for a, b in zip(lo, hi)]
    np.testing.assert_allclose(_range_max(values, lo, hi), expected)
