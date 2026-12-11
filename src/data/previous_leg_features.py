"""Previous leg of the same aircraft arriving at the origin airport (Issue #55).

For each flight, the previous leg is the preceding flight of the same TAIL_NUM
(by scheduled departure) whose DEST is the current ORIGIN. Its outcome is only
used if it was already known at prediction time (`cutoff` = CRS_DEP_TIME minus
`lead_minutes`); the flight's own outcome is never used.

Time zones: the previous leg's arrival and the current departure happen at the
same airport, so both are local times of that airport and can be compared
directly. Scheduled arrivals after midnight, or across the date line (Guam,
Saipan), are placed on the right day (src/data/flight_times.py, #68).

PREV_LEG_STATUS
  0 no usable previous leg (unknown TAIL_NUM, chain broken, or > max_gap_hours)
  1 previous leg arrived before the cutoff -> real arrival delay and ground slack
  2 previous leg not arrived (or outcome unknown) at the cutoff -> the delay is
    only known to be at least `cutoff - scheduled arrival`, so that lower bound is used
"""

import numpy as np
import pandas as pd

from src.data.flight_times import arrival_delay, date_line_days, scheduled_times

PREVIOUS_LEG_NUMERIC = ["PREV_ARR_DELAY", "PREV_SCHED_TURNAROUND", "PREV_GROUND_SLACK"]
PREVIOUS_LEG_STATUS = "PREV_LEG_STATUS"
PREVIOUS_LEG_FEATURES = PREVIOUS_LEG_NUMERIC + [PREVIOUS_LEG_STATUS]
NO_PREVIOUS_LEG, ARRIVED, NOT_ARRIVED = 0, 1, 2

REQUIRED_COLUMNS = [
    "FL_DATE",
    "TAIL_NUM",
    "ORIGIN_AIRPORT_ID",
    "DEST_AIRPORT_ID",
    "CRS_DEP_TIME",
    "CRS_ARR_TIME",
    "CRS_ELAPSED_TIME",
]
MINUTE = pd.Timedelta(minutes=1)


def add_previous_leg_features(
    df: pd.DataFrame, *, lead_minutes: int, max_gap_hours: int = 24
) -> pd.DataFrame:
    """Return a copy of `df` with PREVIOUS_LEG_FEATURES, in the same row order.

    `lead_minutes` has no default on purpose: training (config `previous_leg`)
    and inference (#61) must use the same value.
    `ARR_DELAY` (signed, minutes) is read from earlier legs only; rows without it
    (e.g. flights being predicted) are still valid targets.
    """
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns for previous-leg features: {missing}")

    dep, sched_arr = scheduled_times(df)
    arr_delay = arrival_delay(df)
    # Legs are ordered by local departure, which beyond the date line reads a
    # day ahead: one day less there keeps an aircraft's legs in flying order.
    order = (
        dep - pd.to_timedelta(date_line_days(df["ORIGIN_AIRPORT_ID"]), "D").to_numpy()
    )

    work = pd.DataFrame(
        {
            "tail": df["TAIL_NUM"].astype("string").str.strip().str.upper().to_numpy(),
            "dep": dep,
            "order": order,
            "origin": pd.to_numeric(df["ORIGIN_AIRPORT_ID"]).to_numpy(),
            "dest": pd.to_numeric(df["DEST_AIRPORT_ID"]).to_numpy(),
            "sched_arr": sched_arr,
            "actual_arr": sched_arr + pd.to_timedelta(arr_delay, "m").to_numpy(),
            "arr_delay": arr_delay,
        }
    )
    work.loc[work["tail"] == "", "tail"] = pd.NA
    work = work.sort_values(["tail", "order"], kind="stable")
    prev = work.groupby("tail", sort=False)[
        ["order", "dest", "sched_arr", "actual_arr", "arr_delay"]
    ].shift(1)

    valid = (
        work["tail"].notna()
        & (prev["dest"] == work["origin"])
        & prev["sched_arr"].notna()  # NaT: inconsistent schedule, landing unknown
        & (work["order"] > prev["order"])
        & (work["order"] - prev["order"] <= pd.Timedelta(hours=max_gap_hours))
    )
    cutoff = work["dep"] - pd.Timedelta(minutes=lead_minutes)
    arrived = valid & prev["actual_arr"].notna() & (prev["actual_arr"] < cutoff)
    not_arrived = valid & ~arrived

    turnaround = ((work["dep"] - prev["sched_arr"]) / MINUTE).where(valid)
    delay_lower_bound = ((cutoff - prev["sched_arr"]) / MINUTE).clip(lower=0)
    delay = prev["arr_delay"].where(arrived, delay_lower_bound.where(not_arrived))

    features = pd.DataFrame(
        {
            "PREV_ARR_DELAY": delay,
            "PREV_SCHED_TURNAROUND": turnaround,
            "PREV_GROUND_SLACK": turnaround - delay,
            PREVIOUS_LEG_STATUS: np.select(
                [arrived, not_arrived], [ARRIVED, NOT_ARRIVED], NO_PREVIOUS_LEG
            ),
        },
        index=work.index,
    ).sort_index()

    # Shallow copy: the new columns go only to `out`, and `df` is not duplicated.
    out = df.copy(deep=False)
    for col in PREVIOUS_LEG_FEATURES:
        out[col] = features[col].to_numpy()
    out[PREVIOUS_LEG_STATUS] = out[PREVIOUS_LEG_STATUS].astype("int8")
    return out
