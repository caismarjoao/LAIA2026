import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.data.calendar_features import derive_calendar_features
from src.data.clean_data import input_features, preprocessor
from src.inference.predict import predict_flights
from src.inference.schemas import CLASS_LABELS


@pytest.fixture(scope="module")
def trained():
    records = []
    for i in range(90):
        month = 1 + (i % 3)
        day = 1 + (i % 28)
        records.append(
            {
                "FL_DATE": f"2023-{month:02d}-{day:02d}",
                "CRS_DEP_TIME": 600 + (i % 10) * 100,
                "DISTANCE": 200.0 + i,
                "OP_UNIQUE_CARRIER": ("AA" if i % 2 else "DL"),
                "OP_CARRIER_FL_NUM": 1000 + i,
                "TAIL_NUM": f"N{100 + (i % 10)}AA",
                "ORIGIN_AIRPORT_ID": (10135 if i % 2 else 10397),
                "DEST_AIRPORT_ID": (11292 if i % 2 else 12892),
            }
        )
    df = pd.DataFrame(records)[input_features].astype(
        {
            "ORIGIN_AIRPORT_ID": "int32",
            "DEST_AIRPORT_ID": "int32",
            "OP_CARRIER_FL_NUM": "int32",
        }
    )
    y = np.array([i % 3 for i in range(len(df))], dtype="int64")

    pipe = Pipeline(
        steps=[
            ("calendar", FunctionTransformer(derive_calendar_features)),
            ("preprocessor", preprocessor),
            ("classifier", RandomForestClassifier(n_estimators=10, random_state=42)),
        ]
    )
    pipe.fit(df, y)
    return pipe, df


def test_returns_one_category_per_flight(trained):
    model, df = trained
    flights = df.head(5).to_dict(orient="records")
    predictions = predict_flights(model, flights)

    assert len(predictions) == 5
    assert all(pred in set(CLASS_LABELS.values()) for pred in predictions)


def test_same_prediction_as_training_dataframe(trained):
    """The API conversion must give the model the same input as training did."""
    model, df = trained
    sample = df.head(10)
    expected = [CLASS_LABELS[int(label)] for label in model.predict(sample)]
    actual = predict_flights(model, sample.to_dict(orient="records"))

    assert actual == expected


def test_unseen_and_missing_values_do_not_fail(trained):
    model, _ = trained
    flights = [
        {
            "FL_DATE": "2023-02-15",
            "CRS_DEP_TIME": 1430,
            "DISTANCE": 850.0,
            "OP_UNIQUE_CARRIER": "ZZ",
            "OP_CARRIER_FL_NUM": 9999,
            "TAIL_NUM": "N999ZZ",
            "ORIGIN_AIRPORT_ID": 99991,
            "DEST_AIRPORT_ID": 99992,
        },
        {
            "FL_DATE": "2023-02-15",
            "CRS_DEP_TIME": None,
            "DISTANCE": None,
            "OP_UNIQUE_CARRIER": None,
            "OP_CARRIER_FL_NUM": None,
            "TAIL_NUM": None,
            "ORIGIN_AIRPORT_ID": None,
            "DEST_AIRPORT_ID": None,
        },
    ]
    predictions = predict_flights(model, flights)

    assert len(predictions) == 2
    assert all(pred in set(CLASS_LABELS.values()) for pred in predictions)


def test_empty_input_returns_empty_list(trained):
    model, _ = trained
    assert predict_flights(model, []) == []
