import numpy as np
import pandas as pd
import pytest

from src.data.previous_leg_features import (
    ARRIVED,
    NO_PREVIOUS_LEG,
    NOT_ARRIVED,
    add_previous_leg_features,
)


def leg(tail, origin, dest, dep, arr, elapsed, delay, date="2023-03-10"):
    return {
        "FL_DATE": date,
        "TAIL_NUM": tail,
        "ORIGIN_AIRPORT_ID": origin,
        "DEST_AIRPORT_ID": dest,
        "CRS_DEP_TIME": dep,
        "CRS_ARR_TIME": arr,
        "CRS_ELAPSED_TIME": elapsed,
        "ARR_DELAY": delay,
    }


def features(rows, **kwargs):
    return add_previous_leg_features(
        pd.DataFrame(rows), **{"lead_minutes": 0, **kwargs}
    )


def test_previous_leg_that_already_arrived():
    out = features(
        [
            leg("N1", 1, 2, 800, 930, 90, 20),  # arrives 09:50
            leg("N1", 2, 3, 1100, 1230, 90, 0),
        ]
    )
    row = out.iloc[1]
    assert row["PREV_LEG_STATUS"] == ARRIVED
    assert row["PREV_ARR_DELAY"] == 20
    assert row["PREV_SCHED_TURNAROUND"] == 90
    assert row["PREV_GROUND_SLACK"] == 70
    assert out.iloc[0]["PREV_LEG_STATUS"] == NO_PREVIOUS_LEG


def test_previous_leg_still_in_the_air_uses_only_known_lower_bound():
    out = features(
        [
            leg("N1", 1, 2, 800, 930, 90, 120),  # really arrives 11:30
            leg("N1", 2, 3, 1000, 1130, 90, 0),
        ]
    )
    row = out.iloc[1]
    assert row["PREV_LEG_STATUS"] == NOT_ARRIVED
    # At 10:00 we only know it is >= 30 min late, not the real 120.
    assert row["PREV_ARR_DELAY"] == 30
    assert row["PREV_GROUND_SLACK"] == 0


def test_own_outcome_and_future_outcomes_never_change_the_features():
    rows = [
        leg("N1", 1, 2, 800, 930, 90, 120),
        leg("N1", 2, 3, 1000, 1130, 90, 0),
        leg("N1", 3, 1, 1300, 1430, 90, 5),
    ]
    base = features(rows)
    rows[1]["ARR_DELAY"] = 999  # current flight's own result
    rows[0]["ARR_DELAY"] = 500  # previous leg lands after the cutoff anyway
    changed = features(rows)

    pd.testing.assert_series_equal(
        base.iloc[1][["PREV_ARR_DELAY", "PREV_LEG_STATUS"]],
        changed.iloc[1][["PREV_ARR_DELAY", "PREV_LEG_STATUS"]],
    )


def test_lead_time_moves_the_cutoff_earlier():
    rows = [
        leg("N1", 1, 2, 800, 930, 90, 20),  # arrives 09:50
        leg("N1", 2, 3, 1000, 1130, 90, 0),
    ]
    assert features(rows).iloc[1]["PREV_LEG_STATUS"] == ARRIVED
    late = features(rows, lead_minutes=30).iloc[1]  # predicting at 09:30
    assert late["PREV_LEG_STATUS"] == NOT_ARRIVED
    assert late["PREV_ARR_DELAY"] == 0


def test_chain_must_end_at_current_origin():
    out = features(
        [leg("N1", 1, 2, 800, 930, 90, 0), leg("N1", 5, 3, 1100, 1230, 90, 0)]
    )
    assert out.iloc[1]["PREV_LEG_STATUS"] == NO_PREVIOUS_LEG
    assert np.isnan(out.iloc[1]["PREV_ARR_DELAY"])


@pytest.mark.parametrize("tail", [None, "", "  "])
def test_missing_tail_number_has_no_previous_leg(tail):
    out = features(
        [leg(tail, 1, 2, 800, 930, 90, 0), leg(tail, 2, 3, 1100, 1230, 90, 0)]
    )
    assert (out["PREV_LEG_STATUS"] == NO_PREVIOUS_LEG).all()


def test_gap_longer_than_max_is_ignored():
    rows = [
        leg("N1", 1, 2, 800, 930, 90, 0, date="2023-03-10"),
        leg("N1", 2, 3, 900, 1030, 90, 0, date="2023-03-11"),  # 25 h later
    ]
    assert features(rows).iloc[1]["PREV_LEG_STATUS"] == NO_PREVIOUS_LEG
    assert features(rows, max_gap_hours=48).iloc[1]["PREV_LEG_STATUS"] == ARRIVED


def test_overnight_arrival_is_placed_on_the_next_day():
    rows = [
        # Red-eye: departs 23:00, 330 min flight, +2 h time-zone change -> 06:30 next day.
        leg("N1", 1, 2, 2300, 630, 330, 10, date="2023-03-10"),
        leg("N1", 2, 3, 800, 930, 90, 0, date="2023-03-11"),
    ]
    row = features(rows).iloc[1]
    assert row["PREV_SCHED_TURNAROUND"] == 90
    assert row["PREV_GROUND_SLACK"] == 80


def test_row_order_and_index_are_preserved_and_bts_dates_accepted():
    rows = [
        leg("N2", 2, 3, 1100, 1230, 90, 0, date="3/10/2023 12:00:00 AM"),
        leg("N1", 1, 2, 800, 930, 90, 15, date="3/10/2023 12:00:00 AM"),
        leg("N2", 1, 2, 800, 930, 90, 25, date="3/10/2023 12:00:00 AM"),
    ]
    df = pd.DataFrame(rows, index=[30, 10, 20])
    out = add_previous_leg_features(df, lead_minutes=0)

    assert list(out.index) == [30, 10, 20]
    assert out.loc[30, "PREV_ARR_DELAY"] == 25
    assert out.loc[10, "PREV_LEG_STATUS"] == NO_PREVIOUS_LEG


def test_flights_without_outcome_can_be_scored():
    """Inference rows have no ARR_DELAY column at all."""
    rows = [leg("N1", 1, 2, 800, 930, 90, 0), leg("N1", 2, 3, 1100, 1230, 90, 0)]
    df = pd.DataFrame(rows).drop(columns="ARR_DELAY")
    assert (
        add_previous_leg_features(df, lead_minutes=0).iloc[1]["PREV_LEG_STATUS"]
        == NOT_ARRIVED
    )
