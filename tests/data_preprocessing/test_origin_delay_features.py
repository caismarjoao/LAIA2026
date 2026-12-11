import numpy as np
import pandas as pd
import pytest

from src.data.origin_delay_features import (
    ORIGIN_DELAY_FEATURES,
    ORIGIN_DEPARTURE_FEATURES,
    _range_max,
    add_origin_delay_features,
    add_origin_departure_features,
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
    expected = [
        values[a:b].max() if b > a else np.nan for a, b in zip(lo, hi, strict=True)
    ]
    np.testing.assert_allclose(_range_max(values, lo, hi), expected)


# --- Departures from ORIGIN (#54, departures version) ---


def departure(origin, dep, dep_delay, taxi_out, date="2023-03-10"):
    """A flight leaving `origin`; it takes off at dep + dep_delay + taxi_out."""
    return {
        "FL_DATE": date,
        "ORIGIN_AIRPORT_ID": origin,
        "CRS_DEP_TIME": dep,
        "CRS_ARR_TIME": (dep + 100) % 2400,
        "CRS_ELAPSED_TIME": 60,
        "DEP_DELAY": dep_delay,
        "TAXI_OUT": taxi_out,
    }


def departures(rows, **kwargs):
    kwargs = {"lead_minutes": 0, "window_hours": 2, **kwargs}
    return add_origin_departure_features(pd.DataFrame(rows), **kwargs)


def departing_now():
    return departure(ORIGIN, 1200, np.nan, np.nan)  # being predicted, 12:00


def test_aggregates_departures_that_took_off_from_origin_in_the_window():
    rows = [
        departing_now(),
        departure(ORIGIN, 1000, 10, 20),  # takes off 10:30
        departure(ORIGIN, 1100, 30, 15),  # takes off 11:45
        departure(ORIGIN, 1130, 20, 15),  # takes off 12:05 -> unknown at 12:00
        departure(ORIGIN, 900, 0, 10),  # takes off 09:10 -> before the window
        departure(1, 1100, 50, 10),  # another airport
    ]
    row = departures(rows).iloc[0]
    assert row["ORIGIN_DEP_COUNT"] == 2
    assert row["ORIGIN_DEP_DELAY_MEAN"] == 20
    assert row["ORIGIN_DEP_DELAY_MAX"] == 30
    assert row["ORIGIN_DEP_DELAYED_SHARE"] == 0.5
    assert row["ORIGIN_TAXI_OUT_MEAN"] == 17.5


def test_departure_still_at_the_gate_or_taxiing_is_not_known_yet():
    # Left the gate at 11:50 (DEP_DELAY known) but only takes off at 12:10.
    row = departures([departing_now(), departure(ORIGIN, 1130, 20, 20)]).iloc[0]
    assert row["ORIGIN_DEP_COUNT"] == 0


def test_own_departure_is_never_used_even_if_it_left_early():
    rows = [
        departure(ORIGIN, 1200, -10, 5),  # itself: takes off 11:55 < cutoff
        departure(ORIGIN, 1100, 30, 15),
        departure(ORIGIN, 1130, 20, 15),  # takes off 12:05
    ]
    base = departures(rows).iloc[0][ORIGIN_DEPARTURE_FEATURES]
    assert base["ORIGIN_DEP_COUNT"] == 1
    assert base["ORIGIN_DEP_DELAY_MAX"] == 30
    rows[0].update(DEP_DELAY=-30, TAXI_OUT=1)  # the flight's own outcome
    rows[2].update(DEP_DELAY=300)  # takes off even later
    pd.testing.assert_series_equal(
        base, departures(rows).iloc[0][ORIGIN_DEPARTURE_FEATURES]
    )


def test_lead_time_moves_the_departure_window_earlier():
    rows = [
        departing_now(),
        departure(ORIGIN, 1000, 10, 20),  # 10:30
        departure(ORIGIN, 1100, 30, 15),  # 11:45 -> after the 11:00 cutoff
    ]
    row = departures(rows, lead_minutes=60).iloc[0]
    assert row["ORIGIN_DEP_COUNT"] == 1
    assert row["ORIGIN_DEP_DELAY_MEAN"] == 10


def test_departure_taking_off_after_midnight_is_on_the_next_day():
    rows = [
        departure(ORIGIN, 30, np.nan, np.nan, date="2023-03-11"),  # 00:30
        departure(ORIGIN, 2350, 0, 15, date="2023-03-10"),  # takes off 00:05
    ]
    assert departures(rows).iloc[0]["ORIGIN_DEP_COUNT"] == 1


def test_without_outcome_columns_departure_features_are_empty():
    """Inference: the flights sent to the API have no DEP_DELAY/TAXI_OUT."""
    df = pd.DataFrame([departing_now(), departure(ORIGIN, 1100, 30, 15)])
    out = add_origin_departure_features(
        df.drop(columns=["DEP_DELAY", "TAXI_OUT"]), lead_minutes=0
    )
    assert list(out["ORIGIN_DEP_COUNT"]) == [0, 0]
    assert out["ORIGIN_DEP_DELAY_MEAN"].isna().all()


def test_departure_features_need_the_schedule():
    with pytest.raises(ValueError, match="CRS_DEP_TIME"):
        add_origin_departure_features(
            pd.DataFrame([departing_now()]).drop(columns="CRS_DEP_TIME"),
            lead_minutes=0,
        )


@pytest.mark.parametrize("seed", [0, 1])
def test_departure_features_match_brute_force(seed):
    rng = np.random.default_rng(seed)
    n = 300
    minutes = rng.integers(5 * 60, 22 * 60, n)
    df = pd.DataFrame(
        {
            "FL_DATE": "2023-03-10",
            "ORIGIN_AIRPORT_ID": rng.integers(1, 4, n),
            "CRS_DEP_TIME": (minutes // 60) * 100 + minutes % 60,
            "CRS_ARR_TIME": 2359,
            "CRS_ELAPSED_TIME": 60,
            "DEP_DELAY": rng.integers(-15, 120, n).astype(float),
            "TAXI_OUT": rng.integers(3, 40, n).astype(float),
        }
    )
    df.loc[rng.random(n) < 0.1, "TAXI_OUT"] = np.nan
    out = add_origin_departure_features(df, lead_minutes=0, window_hours=1)

    took_off = minutes + df["DEP_DELAY"].to_numpy() + df["TAXI_OUT"].to_numpy()
    origin = df["ORIGIN_AIRPORT_ID"].to_numpy()
    for i in range(n):
        seen = (
            (origin == origin[i])
            & (np.arange(n) != i)
            & (took_off >= minutes[i] - 60)
            & (took_off < minutes[i])
        )
        delays = df["DEP_DELAY"].to_numpy()[seen]
        row = out.iloc[i]
        assert row["ORIGIN_DEP_COUNT"] == seen.sum()
        if seen.any():
            assert row["ORIGIN_DEP_DELAY_MEAN"] == pytest.approx(delays.mean())
            assert row["ORIGIN_DEP_DELAY_MAX"] == delays.max()
            assert row["ORIGIN_DEP_DELAYED_SHARE"] == pytest.approx(
                (delays >= 15).mean()
            )
            assert row["ORIGIN_TAXI_OUT_MEAN"] == pytest.approx(
                df["TAXI_OUT"].to_numpy()[seen].mean()
            )
        else:
            assert np.isnan(row["ORIGIN_DEP_DELAY_MEAN"])
