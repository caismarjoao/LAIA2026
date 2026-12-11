"""Local clock times of a flight, shared by the features that look at other flights."""

import numpy as np
import pandas as pd

SCHEDULE_COLUMNS = ["FL_DATE", "CRS_DEP_TIME", "CRS_ARR_TIME", "CRS_ELAPSED_TIME"]


def _hhmm_to_minutes(values: pd.Series) -> pd.Series:
    hhmm = pd.to_numeric(values, errors="coerce")
    return (hhmm // 100) * 60 + hhmm % 100


def scheduled_times(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Scheduled departure (origin local time) and arrival (destination local time).

    Arrivals after midnight are moved to the right day with CRS_ELAPSED_TIME:
    time-zone differences are < 12 h, so rounding to whole days is unambiguous.
    """
    day = pd.to_datetime(df["FL_DATE"], format="mixed").dt.normalize().to_numpy()
    dep = day + pd.to_timedelta(_hhmm_to_minutes(df["CRS_DEP_TIME"]), "m").to_numpy()
    arr_clock = (
        day + pd.to_timedelta(_hhmm_to_minutes(df["CRS_ARR_TIME"]), "m").to_numpy()
    )
    expected_arr = (
        dep + pd.to_timedelta(pd.to_numeric(df["CRS_ELAPSED_TIME"]), "m").to_numpy()
    )
    day_offset = np.round((expected_arr - arr_clock) / pd.Timedelta(days=1))
    return dep, arr_clock + pd.to_timedelta(day_offset, "D").to_numpy()


def outcome_minutes(df: pd.DataFrame, column: str) -> np.ndarray:
    """An outcome column in minutes; NaN when unknown (e.g. flights being predicted)."""
    if column not in df.columns:
        return np.full(len(df), np.nan)
    return pd.to_numeric(df[column], errors="coerce").to_numpy(dtype="float64")


def arrival_delay(df: pd.DataFrame) -> np.ndarray:
    """Signed ARR_DELAY in minutes; NaN when unknown (e.g. flights being predicted)."""
    return outcome_minutes(df, "ARR_DELAY")
