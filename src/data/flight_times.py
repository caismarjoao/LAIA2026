"""Local clock times of a flight, shared by the features that look at other flights."""

import numpy as np
import pandas as pd

SCHEDULE_COLUMNS = ["FL_DATE", "CRS_DEP_TIME", "CRS_ARR_TIME", "CRS_ELAPSED_TIME"]

# Airports beyond the International Date Line (UTC+10), as BTS AIRPORT_ID: Guam
# and Saipan, the only ones in the 2022-2026 data. Their clocks show almost a
# day more than the rest of the network (UTC-4 to UTC-11).
WEST_OF_DATE_LINE = (12016, 14955)  # GUM, SPN
# Once the date line is accounted for, no two US airports are more than 10 h
# apart (Guam/Saipan vs Puerto Rico); a schedule implying more is inconsistent.
MAX_CLOCK_DIFF_HOURS = 10


def _hhmm_to_minutes(values: pd.Series) -> pd.Series:
    hhmm = pd.to_numeric(values, errors="coerce")
    return (hhmm // 100) * 60 + hhmm % 100


def date_line_days(airport_ids) -> np.ndarray:
    """1 for airports west of the date line (their clock is a day ahead), else 0."""
    return np.isin(pd.to_numeric(airport_ids), WEST_OF_DATE_LINE).astype("int64")


def scheduled_departure(df: pd.DataFrame) -> np.ndarray:
    """Scheduled departure, in the local time of the origin airport."""
    day = pd.to_datetime(df["FL_DATE"], format="mixed").dt.normalize().to_numpy()
    return day + pd.to_timedelta(_hhmm_to_minutes(df["CRS_DEP_TIME"]), "m").to_numpy()


def scheduled_times(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Scheduled departure (origin local time) and arrival (destination local time).

    CRS_ARR_TIME has no date: the arrival day is the one closest to departure +
    CRS_ELAPSED_TIME, the clock difference being < 12 h, except across the date
    line, where it is ~ +-20 h (HNL 15:10 -> GUM 19:00 lands the NEXT day; GUM
    08:05 -> HNL 19:15 the PREVIOUS day): there one day is added or removed
    first (#68). A schedule implying more than MAX_CLOCK_DIFF_HOURS (wrong
    CRS_ELAPSED_TIME) has no reliable arrival day: its arrival is NaT, unknown.
    """
    dep = scheduled_departure(df)
    day = pd.to_datetime(df["FL_DATE"], format="mixed").dt.normalize().to_numpy()
    arr_clock = (
        day + pd.to_timedelta(_hhmm_to_minutes(df["CRS_ARR_TIME"]), "m").to_numpy()
    )
    expected_arr = (
        dep + pd.to_timedelta(pd.to_numeric(df["CRS_ELAPSED_TIME"]), "m").to_numpy()
    )
    shift = date_line_days(df["DEST_AIRPORT_ID"]) - date_line_days(
        df["ORIGIN_AIRPORT_ID"]
    )
    day_offset = np.round((expected_arr - arr_clock) / pd.Timedelta(days=1) + shift)
    arr = arr_clock + pd.to_timedelta(day_offset, "D").to_numpy()
    clock_diff = (arr - expected_arr) / pd.Timedelta(hours=1) - 24 * shift
    arr[~(np.abs(clock_diff) <= MAX_CLOCK_DIFF_HOURS)] = np.datetime64("NaT", "ns")
    return dep, arr


def outcome_minutes(df: pd.DataFrame, column: str) -> np.ndarray:
    """An outcome column in minutes; NaN when unknown (e.g. flights being predicted)."""
    if column not in df.columns:
        return np.full(len(df), np.nan)
    return pd.to_numeric(df[column], errors="coerce").to_numpy(dtype="float64")


def arrival_delay(df: pd.DataFrame) -> np.ndarray:
    """Signed ARR_DELAY in minutes; NaN when unknown (e.g. flights being predicted)."""
    return outcome_minutes(df, "ARR_DELAY")
