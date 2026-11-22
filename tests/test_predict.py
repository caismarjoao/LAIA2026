"""predict_flights with a REAL sklearn pipeline (same preprocessor as training)."""

from datetime import date

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from src.data.clean_data import (
    high_card_categorical,
    low_card_categorical,
    numeric_features,
    preprocessor,
)
from src.inference.predict import predict_flights
from src.inference.schemas import FlightInstance

VALID = {"on_time", "moderate_delay", "severe_delay"}


@pytest.fixture(scope="module")
def trained():
    records = []
    for i in range(90):
        month = 1 + (i % 3)
        day = 1 + (i % 28)
        records.append(
            {
                "YEAR": 2023,
                "MONTH": month,
                "DAY_OF_MONTH": day,
                "DAY_OF_WEEK": date(2023, month, day).isoweekday(),
                "QUARTER": (month - 1) // 3 + 1,
                "CRS_DEP_TIME": 600 + (i % 10) * 100,
                "DISTANCE": 200.0 + i,
                "OP_UNIQUE_CARRIER": ("AA" if i % 2 else "DL"),
                "OP_CARRIER_FL_NUM": 1000 + i,
                "TAIL_NUM": f"N{100 + (i % 10)}AA",
                "ORIGIN_AIRPORT_ID": (10135 if i % 2 else 10397),
                "DEST_AIRPORT_ID": (11292 if i % 2 else 12892),
            }
        )
    features = numeric_features + low_card_categorical + high_card_categorical
    df = pd.DataFrame(records)[features].astype(
        {"ORIGIN_AIRPORT_ID": "int32", "DEST_AIRPORT_ID": "int32"}
    )
    model = Pipeline(
        [
            ("preprocessor", preprocessor),
            ("classifier", RandomForestClassifier(n_estimators=6, random_state=42)),
        ]
    )
    model.fit(df, np.array([i % 3 for i in range(len(df))]))
    return model, df


def from_api(raw: dict) -> dict:
    """Same path as the API: validate a raw BTS record, keep model features."""
    return FlightInstance.model_validate(raw).to_model_features()


def test_returns_one_category_per_flight(trained):
    model, df = trained
    flights = df.head(5).to_dict(orient="records")
    results = predict_flights(model, flights)
    assert len(results) == 5
    assert set(results) <= VALID


def test_same_prediction_as_training_dataframe(trained):
    """The API conversion must give the model the same input as training did."""
    model, df = trained
    labels = {0: "on_time", 1: "moderate_delay", 2: "severe_delay"}
    expected = [labels[int(c)] for c in model.predict(df.head(10))]
    flights = [
        from_api(
            {
                "FL_DATE": f"{r['YEAR']}-{r['MONTH']:02d}-{r['DAY_OF_MONTH']:02d}",
                **{k: r[k] for k in r if k not in ("YEAR", "MONTH", "DAY_OF_MONTH")},
            }
        )
        for r in df.head(10).to_dict(orient="records")
    ]
    assert predict_flights(model, flights) == expected


def test_unseen_and_missing_values_do_not_fail(trained):
    model, _ = trained
    flights = [
        from_api(
            {
                "FL_DATE": "2026-11-20",
                "OP_UNIQUE_CARRIER": "ZZ",
                "TAIL_NUM": "NEW123",
                "ORIGIN_AIRPORT_ID": 99999,
                "DEST_AIRPORT_ID": None,
                "CRS_DEP_TIME": 900,
            }
        ),
        from_api({"FL_DATE": "2026-11-21"}),
    ]
    results = predict_flights(model, flights)
    assert len(results) == 2
    assert set(results) <= VALID


def test_empty_input_returns_empty_list(trained):
    model, _ = trained
    assert predict_flights(model, []) == []
