"""Pure inference, independent from HTTP, Docker and the MLflow API."""
import pandas as pd

from src.data.clean_data import numeric_features


def predict_flights(model, flights: list[dict]) -> list[dict]:
    if not flights:
        raise ValueError("At least one flight is required")
    if not hasattr(model, "feature_names_in_"):
        raise RuntimeError("Trained pipeline has no feature_names_in_")

    features = list(model.feature_names_in_)
    expected = set(features)
    for index, flight in enumerate(flights):
        missing = sorted(expected - set(flight))
        unexpected = sorted(set(flight) - expected)
        if missing or unexpected:
            raise ValueError(
                f"Flight {index}: missing={missing}, unexpected={unexpected}"
            )

    X = pd.DataFrame.from_records(flights)[features].copy()
    for col in numeric_features:
        if col in X.columns:
            X[col] = pd.to_numeric(X[col], errors="raise").astype("float32")

    for col in ("ORIGIN_AIRPORT_ID", "DEST_AIRPORT_ID"):
        if col in X.columns:
            values = pd.to_numeric(X[col], errors="raise")
            if values.isna().any() or (values % 1 != 0).any():
                raise ValueError(f"{col}: airport IDs must be integers")
            X[col] = values.astype("int32")

    # The saved sklearn Pipeline applies fitted preprocessing automatically.
    predicted = model.predict(X)
    probabilities = model.predict_proba(X)
    labels = model.classes_
    if len(predicted) != len(flights) or len(probabilities) != len(flights):
        raise RuntimeError("Model prediction count does not match request count")

    return [
        {
            "predicted_delay_class": int(pred),
            "probabilities": {
                str(int(label)): float(prob)
                for label, prob in zip(labels, proba)
            },
        }
        for pred, proba in zip(predicted, probabilities)
    ]
