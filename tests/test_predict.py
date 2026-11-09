
from datetime import date

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from src.data.clean_data import (
    preprocessor,
    numeric_features,
    low_card_categorical,
    high_card_categorical,
)
from src.inference.predict import predict_flights


def test_prediction_probabilities():
    records = []

    for i in range(80):
        month = 1 + (i % 3)
        day = 1 + (i % 28)

        records.append({
            "YEAR": 2025,
            "MONTH": month,
            "DAY_OF_MONTH": day,
            "DAY_OF_WEEK": date(
                2025, month, day
            ).isoweekday(),
            "QUARTER": (month - 1) // 3 + 1,
            "CRS_DEP_TIME": 600 + (i % 10) * 100,
            "DISTANCE": 200.0 + i,
            "OP_UNIQUE_CARRIER": (
                "AA" if i % 2 else "DL"
            ),
            "OP_CARRIER_FL_NUM": 1000 + i,
            "TAIL_NUM": f"N{100 + (i % 10)}AA",
            "ORIGIN_AIRPORT_ID": (
                10135 if i % 2 else 10397
            ),
            "DEST_AIRPORT_ID": (
                11292 if i % 2 else 12892
            ),
        })

    df = pd.DataFrame(records)

    features = (
        numeric_features
        + low_card_categorical
        + high_card_categorical
    )

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=6,
            random_state=42
        )),
    ])

    # Train the test model
    model.fit(
        df[features],
        np.array([i % 2 for i in range(len(df))])
    )

    # Predict two flights
    model_inputs = df[features].head(2).to_dict(
        orient="records"
    )

    results = predict_flights(model, model_inputs)

    # Validate prediction count
    assert len(results) == 2

    # Validate predictions
    for result in results:
        assert "predicted_delay_class" in result
        assert "probabilities" in result

        probabilities = result["probabilities"]

        assert len(probabilities) > 0

        assert all(
            0.0 <= p <= 1.0
            for p in probabilities.values()
        )

        assert abs(
            sum(probabilities.values()) - 1.0
        ) < 1e-6
