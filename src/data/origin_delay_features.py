"""Delays of the flights that recently landed at the origin airport (Issue #54).

For each flight, look at the arrivals at its ORIGIN that actually landed in the
window [cutoff - window_hours, cutoff), with cutoff = CRS_DEP_TIME - lead_minutes:

  ORIGIN_ARR_COUNT          number of those arrivals (0 = none -> other columns missing)
  ORIGIN_ARR_DELAY_MEAN     mean ARR_DELAY (minutes)
  ORIGIN_ARR_DELAY_MAX      max ARR_DELAY (minutes)
  ORIGIN_ARR_DELAYED_SHARE  share with ARR_DELAY >= 15 min

Only arrivals are used because the BTS download has no departure delay/time.
An arrival that lands after the cutoff is not known yet and is ignored; the
flight itself departs from ORIGIN, so it is never one of these arrivals.

Time zones: an arrival at ORIGIN and the departure from ORIGIN are both local
times of that airport, so they are compared directly.
"""

import numpy as np
import pandas as pd

from src.data.flight_times import SCHEDULE_COLUMNS, arrival_delay, scheduled_times

ORIGIN_DELAY_FEATURES = [
    "ORIGIN_ARR_COUNT",
    "ORIGIN_ARR_DELAY_MEAN",
    "ORIGIN_ARR_DELAY_MAX",
    "ORIGIN_ARR_DELAYED_SHARE",
]
DELAYED_MINUTES = 15
REQUIRED_COLUMNS = SCHEDULE_COLUMNS + ["ORIGIN_AIRPORT_ID", "DEST_AIRPORT_ID"]


def _to_minutes(times: np.ndarray) -> np.ndarray:
    return times.astype("datetime64[m]").astype("int64")


def _range_max(values: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """max(values[lo:hi]) for every pair (NaN for empty ranges), via a sparse table."""
    out = np.full(len(lo), np.nan)
    nonempty = hi > lo
    if not nonempty.any():
        return out
    levels = [values]  # levels[k][i] = max(values[i : i + 2**k])
    while 2 ** len(levels) <= len(values):
        prev, half = levels[-1], 2 ** (len(levels) - 1)
        levels.append(np.maximum(prev[:-half], prev[half:]))
    lo, hi = lo[nonempty], hi[nonempty]
    level = np.floor(np.log2(hi - lo)).astype(int)
    result = np.empty(len(lo))
    for k in np.unique(level):
        rows = level == k
        table = levels[k]
        result[rows] = np.maximum(table[lo[rows]], table[hi[rows] - 2**k])
    out[nonempty] = result
    return out


def add_origin_delay_features(
    df: pd.DataFrame, *, lead_minutes: int, window_hours: float = 2
) -> pd.DataFrame:
    """Return a copy of `df` with ORIGIN_DELAY_FEATURES, in the same row order.

    `lead_minutes` has no default on purpose: training and inference (#61) must
    use the same value as the previous-leg features.
    """
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns for origin-delay features: {missing}")

    dep, sched_arr = scheduled_times(df)
    delay = arrival_delay(df)
    cutoff = _to_minutes(dep) - lead_minutes
    start = cutoff - int(window_hours * 60)
    landed = _to_minutes(sched_arr) + np.nan_to_num(delay).astype("int64")
    origin = pd.to_numeric(df["ORIGIN_AIRPORT_ID"]).to_numpy()
    dest = pd.to_numeric(df["DEST_AIRPORT_ID"]).to_numpy()

    count = np.zeros(len(df), dtype="int32")
    mean, worst, share = (np.full(len(df), np.nan) for _ in range(3))

    known = np.flatnonzero(~np.isnan(delay))
    arrivals_by_airport = {
        airport: known[positions]
        for airport, positions in pd.Series(known).groupby(dest[known]).indices.items()
    }
    for airport, departures in pd.Series(origin).groupby(origin).indices.items():
        arrivals = arrivals_by_airport.get(airport)
        if arrivals is None:
            continue
        order = np.argsort(landed[arrivals], kind="stable")
        times, delays = landed[arrivals][order], delay[arrivals][order]
        lo = np.searchsorted(times, start[departures], side="left")
        hi = np.searchsorted(times, cutoff[departures], side="left")
        n = hi - lo
        sum_delay = np.concatenate([[0.0], np.cumsum(delays)])
        n_delayed = np.concatenate([[0], np.cumsum(delays >= DELAYED_MINUTES)])
        with np.errstate(invalid="ignore", divide="ignore"):
            mean[departures] = (sum_delay[hi] - sum_delay[lo]) / n
            share[departures] = (n_delayed[hi] - n_delayed[lo]) / n
        worst[departures] = _range_max(delays, lo, hi)
        count[departures] = n

    out = df.copy()
    out["ORIGIN_ARR_COUNT"] = count
    out["ORIGIN_ARR_DELAY_MEAN"] = mean
    out["ORIGIN_ARR_DELAY_MAX"] = worst
    out["ORIGIN_ARR_DELAYED_SHARE"] = share
    return out
