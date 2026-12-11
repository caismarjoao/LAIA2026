"""Delays of the flights that recently landed at / took off from the origin airport (#54).

For each flight, look at the arrivals at its ORIGIN that actually landed in the
window [cutoff - window_hours, cutoff), with cutoff = CRS_DEP_TIME - lead_minutes:

  ORIGIN_ARR_COUNT          number of those arrivals (0 = none -> other columns missing)
  ORIGIN_ARR_DELAY_MEAN     mean ARR_DELAY (minutes)
  ORIGIN_ARR_DELAY_MAX      max ARR_DELAY (minutes)
  ORIGIN_ARR_DELAYED_SHARE  share with ARR_DELAY >= 15 min

and (add_origin_departure_features) at the other departures from ORIGIN that
actually took off (wheels off = scheduled departure + DEP_DELAY + TAXI_OUT) in
the same kind of window. Only then are both their DEP_DELAY and TAXI_OUT known:

  ORIGIN_DEP_COUNT          number of those departures (0 = none -> other columns missing)
  ORIGIN_DEP_DELAY_MEAN     mean DEP_DELAY (minutes)
  ORIGIN_DEP_DELAY_MAX      max DEP_DELAY (minutes)
  ORIGIN_DEP_DELAYED_SHARE  share with DEP_DELAY >= 15 min
  ORIGIN_TAXI_OUT_MEAN      mean TAXI_OUT (minutes): ground congestion

A flight that lands / takes off after the cutoff is not known yet and is
ignored. The flight itself departs from ORIGIN: it is never one of the
arrivals, and it is explicitly excluded from the departures (it could have
taken off before its own cutoff only by leaving early, e.g. with lead 0).

Time zones: arrivals at and departures from ORIGIN are all local times of that
airport, so they are compared directly. Delays are added to the scheduled
datetime, so flights crossing midnight need no special case. The arrival day
across the date line, and arrivals with an inconsistent schedule (never used),
are handled in src/data/flight_times.py (#68).
"""

import numpy as np
import pandas as pd

from src.data.flight_times import (
    SCHEDULE_COLUMNS,
    arrival_delay,
    outcome_minutes,
    scheduled_departure,
    scheduled_times,
)

ORIGIN_DELAY_FEATURES = [
    "ORIGIN_ARR_COUNT",
    "ORIGIN_ARR_DELAY_MEAN",
    "ORIGIN_ARR_DELAY_MAX",
    "ORIGIN_ARR_DELAYED_SHARE",
]
ORIGIN_DEPARTURE_FEATURES = [
    "ORIGIN_DEP_COUNT",
    "ORIGIN_DEP_DELAY_MEAN",
    "ORIGIN_DEP_DELAY_MAX",
    "ORIGIN_DEP_DELAYED_SHARE",
    "ORIGIN_TAXI_OUT_MEAN",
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


def _window_sum(values, lo, hi, rank, is_self) -> np.ndarray:
    """sum(values[lo:hi]) for every pair, without the flight's own value (at rank)."""
    cumulative = np.concatenate([[0.0], np.cumsum(values)])
    own = np.where(is_self, values[rank], 0.0)
    return cumulative[hi] - cumulative[lo] - own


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

    known = np.flatnonzero(~np.isnan(delay) & ~np.isnat(sched_arr))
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

    # Shallow copy: the new columns go only to `out`, and `df` is not duplicated.
    out = df.copy(deep=False)
    out["ORIGIN_ARR_COUNT"] = count
    out["ORIGIN_ARR_DELAY_MEAN"] = mean
    out["ORIGIN_ARR_DELAY_MAX"] = worst
    out["ORIGIN_ARR_DELAYED_SHARE"] = share
    return out


def add_origin_departure_features(
    df: pd.DataFrame, *, lead_minutes: int, window_hours: float = 2
) -> pd.DataFrame:
    """Return a copy of `df` with ORIGIN_DEPARTURE_FEATURES, in the same row order.

    `lead_minutes` has no default on purpose: same value as the other features
    from other flights. `DEP_DELAY`/`TAXI_OUT` are read from other flights only;
    rows without them (e.g. flights being predicted) still get features.
    """
    required = SCHEDULE_COLUMNS + ["ORIGIN_AIRPORT_ID"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns for origin-departure features: {missing}")

    dep = scheduled_departure(df)
    dep_delay = outcome_minutes(df, "DEP_DELAY")
    taxi_out = outcome_minutes(df, "TAXI_OUT")
    scheduled = _to_minutes(dep)
    cutoff = scheduled - lead_minutes
    start = cutoff - int(window_hours * 60)
    known = ~np.isnan(dep_delay) & ~np.isnan(taxi_out)
    took_off = scheduled + np.nan_to_num(dep_delay + taxi_out).astype("int64")
    origin = pd.to_numeric(df["ORIGIN_AIRPORT_ID"]).to_numpy()

    count = np.zeros(len(df), dtype="int32")
    mean, worst, share, taxi = (np.full(len(df), np.nan) for _ in range(4))
    rank_of = np.full(len(df), -1)  # position among its airport's departures

    for flights in pd.Series(origin).groupby(origin).indices.values():
        events = flights[known[flights]]
        if len(events) == 0:
            continue
        events = events[np.argsort(took_off[events], kind="stable")]
        rank_of[events] = np.arange(len(events))
        delays, taxis = dep_delay[events], taxi_out[events]
        lo = np.searchsorted(took_off[events], start[flights], side="left")
        hi = np.searchsorted(took_off[events], cutoff[flights], side="left")
        rank = rank_of[flights]
        is_self = (rank >= lo) & (rank < hi)  # never use the flight's own outcome
        n = hi - lo - is_self
        window = (lo, hi, rank, is_self)

        with np.errstate(invalid="ignore", divide="ignore"):
            mean[flights] = _window_sum(delays, *window) / n
            share[flights] = _window_sum(delays >= DELAYED_MINUTES, *window) / n
            taxi[flights] = _window_sum(taxis, *window) / n
        worst[flights] = np.fmax(
            _range_max(delays, lo, np.where(is_self, rank, hi)),
            _range_max(delays, np.where(is_self, rank + 1, hi), hi),
        )
        count[flights] = n

    # Shallow copy: the new columns go only to `out`, and `df` is not duplicated.
    out = df.copy(deep=False)
    out["ORIGIN_DEP_COUNT"] = count
    out["ORIGIN_DEP_DELAY_MEAN"] = mean
    out["ORIGIN_DEP_DELAY_MAX"] = worst
    out["ORIGIN_DEP_DELAYED_SHARE"] = share
    out["ORIGIN_TAXI_OUT_MEAN"] = taxi
    return out
