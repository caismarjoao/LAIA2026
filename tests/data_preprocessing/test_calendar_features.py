import numpy as np
import pandas as pd
import pytest

from src.data.calendar_features import (
    DERIVED_CALENDAR_FEATURES,
    derive_calendar_features,
)


def test_derive_calendar_features_valid_dates():
    df = pd.DataFrame(
        {
            "FL_DATE": ["2024-01-01", "2024-02-29", "2024-12-31"],
            "YEAR": [2024, 2024, 2024],
            "DISTANCE": [500.0, 600.0, 700.0],
        }
    )

    result = derive_calendar_features(df)

    assert "FL_DATE" not in result.columns
    assert "YEAR" not in result.columns
    for col in DERIVED_CALENDAR_FEATURES:
        assert col in result.columns

    # 2024-01-01 foi segunda-feira (1), 2024-02-29 foi quinta-feira (4)
    assert list(result["MONTH"]) == [1.0, 2.0, 12.0]
    assert list(result["DAY_OF_MONTH"]) == [1.0, 29.0, 31.0]
    assert list(result["DAY_OF_WEEK"]) == [1.0, 4.0, 2.0]

    for sin_cos in ("MONTH_SIN", "MONTH_COS", "DAY_OF_WEEK_SIN", "DAY_OF_WEEK_COS"):
        assert np.all((result[sin_cos] >= -1.0) & (result[sin_cos] <= 1.0))


@pytest.mark.parametrize(
    "invalid_date",
    ["2023-02-30", "15-06-2023", "2023/06/15", "invalid-date", None],
)
def test_derive_calendar_features_rejects_invalid_dates(invalid_date):
    df = pd.DataFrame({"FL_DATE": [invalid_date], "DISTANCE": [500.0]})

    with pytest.raises(ValueError):
        derive_calendar_features(df)
