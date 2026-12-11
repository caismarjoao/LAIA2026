"""Pure inference, independent from HTTP, Docker and the MLflow API."""

import numpy as np
import pandas as pd

from src.data.clean_data import numeric_features
from src.inference.lookup import FEATURE_DTYPES
from src.inference.schemas import CLASS_LABELS

INTEGER_ID_COLUMNS = ("ORIGIN_AIRPORT_ID", "DEST_AIRPORT_ID", "OP_CARRIER_FL_NUM")


def add_lookup_features(lookup, names: list[str], flights: list[dict]) -> list[dict]:
    """Each flight with the features from other flights computed by the lookup.

    The values come only from the lookup store, never from the request (the
    request schema drops these fields). Windows without data stay missing, as in
    the processed training data, so the model pipeline imputes them exactly as
    in training (median); they become None, so the prediction log stores null.
    """
    if not names or not flights:
        return flights
    values = lookup.features(flights, fill_means=False)[names]
    rows = values.astype(object).where(values.notna(), None).to_dict("records")
    return [{**flight, **row} for flight, row in zip(flights, rows, strict=True)]


def build_model_input(model, flights: list[dict]) -> pd.DataFrame:
    """Build the DataFrame with the same columns/dtypes used in training.

    Missing values (None) become NaN so the pipeline imputers handle them.
    """
    if not hasattr(model, "feature_names_in_"):
        raise RuntimeError("Trained pipeline has no feature_names_in_")

    features = list(model.feature_names_in_)
    for index, flight in enumerate(flights):
        missing = sorted(set(features) - set(flight))
        if missing:
            raise ValueError(f"Flight {index}: missing={missing}")

    X = pd.DataFrame.from_records(flights, columns=features)
    for col in numeric_features:
        if col in X.columns:
            X[col] = pd.to_numeric(X[col], errors="raise").astype("float32")
    # Features from other flights: the dtypes of the processed training data.
    for col, dtype in FEATURE_DTYPES.items():
        if col in X.columns:
            X[col] = pd.to_numeric(X[col], errors="raise").astype(dtype)

    # In training these are int32 and the encoder converts them to text ("10135").
    # Keep Python ints in an object column so a missing value stays NaN instead
    # of turning the whole column into float ("10135.0" would be an unseen value).
    for col in INTEGER_ID_COLUMNS:
        if col in X.columns:
            X[col] = pd.Series(
                [int(v) if pd.notna(v) else np.nan for v in X[col]],
                index=X.index,
                dtype=object,
            )
    return X


def predict_flights(model, flights: list[dict]) -> list[str]:
    """Return one delay category per flight, in the same order as the input."""
    if not flights:
        return []

    X = build_model_input(model, flights)
    # The saved sklearn Pipeline applies the fitted preprocessing automatically.
    predicted = model.predict(X)
    if len(predicted) != len(flights):
        raise RuntimeError("Model prediction count does not match request count")

    try:
        return [CLASS_LABELS[int(label)] for label in predicted]
    except KeyError as exc:
        raise RuntimeError(f"Model returned an unknown class: {exc}") from exc
