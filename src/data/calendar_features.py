import re

import numpy as np
import pandas as pd

ISO_DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")

DERIVED_CALENDAR_FEATURES = [
    "MONTH",
    "DAY_OF_MONTH",
    "DAY_OF_WEEK",
    "MONTH_SIN",
    "MONTH_COS",
    "DAY_OF_WEEK_SIN",
    "DAY_OF_WEEK_COS",
]


def derive_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Deriva features de calendário e cíclicas a partir de FL_DATE (YYYY-MM-DD)."""
    if "FL_DATE" not in df.columns:
        raise ValueError("Coluna obrigatória 'FL_DATE' em falta.")

    out = df.copy()
    fl_date = out["FL_DATE"]

    if fl_date.isna().any():
        raise ValueError("FL_DATE contém valores nulos.")

    if pd.api.types.is_datetime64_any_dtype(fl_date):
        parsed = pd.to_datetime(fl_date)
    else:
        date_strings = fl_date.astype(str).str.strip()
        if not date_strings.str.match(ISO_DATE_PATTERN).all():
            raise ValueError("Formato de FL_DATE inválido. Esperado YYYY-MM-DD.")
        parsed = pd.to_datetime(date_strings, format="%Y-%m-%d", errors="raise")

    month = parsed.dt.month.astype("float32")
    day_of_month = parsed.dt.day.astype("float32")
    # ISO weekday: segunda-feira = 1, domingo = 7 (igual à convenção BTS)
    day_of_week = (parsed.dt.day_of_week + 1).astype("float32")

    out["MONTH"] = month
    out["DAY_OF_MONTH"] = day_of_month
    out["DAY_OF_WEEK"] = day_of_week

    # Codificação cíclica para preservar continuidade (dezembro -> janeiro, domingo -> segunda)
    out["MONTH_SIN"] = np.sin(2 * np.pi * month / 12.0).astype("float32")
    out["MONTH_COS"] = np.cos(2 * np.pi * month / 12.0).astype("float32")
    out["DAY_OF_WEEK_SIN"] = np.sin(2 * np.pi * day_of_week / 7.0).astype("float32")
    out["DAY_OF_WEEK_COS"] = np.cos(2 * np.pi * day_of_week / 7.0).astype("float32")

    return out.drop(columns=["FL_DATE", "YEAR", "QUARTER"], errors="ignore")
