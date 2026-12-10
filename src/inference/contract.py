"""Fail fast if the shipped model and the published API contract disagree.

The allowlist (MODEL_FEATURES) is the critical anti-leakage mechanism:
the endpoint cannot pass any other flight attributes to the model.
"""

from src.inference.schemas import (
    CLASS_LABELS,
    MODEL_FEATURES,
    SUPPORTED_FEATURE_CONTRACTS,
)

# Post-departure, outcome, and target fields are prohibited in the input.
# Expand this list if your actual dataset uses other leakage-prone names.
LEAKAGE_FEATURES = {
    "ACTUAL_ELAPSED_TIME",
    "AIR_TIME",
    "ARR_DEL15",
    "ARR_DELAY",
    "ARR_DELAY_GROUP",
    "ARR_DELAY_NEW",
    "ARR_TIME",
    "CANCELLED",
    "CARRIER_DELAY",
    "DELAY_CLASS",
    "DEP_DEL15",
    "DEP_DELAY",
    "DEP_DELAY_GROUP",
    "DEP_DELAY_NEW",
    "DEP_TIME",
    "DIVERTED",
    "LATE_AIRCRAFT_DELAY",
    "NAS_DELAY",
    "SECURITY_DELAY",
    "TAXI_IN",
    "TAXI_OUT",
    "WEATHER_DELAY",
    "WHEELS_OFF",
    "WHEELS_ON",
}


def assert_model_contract(model):
    if not hasattr(model, "feature_names_in_"):
        raise RuntimeError(
            "Model is missing feature_names_in_ (cannot verify input contract)"
        )

    actual = list(model.feature_names_in_)
    expected = next(
        (list(c) for c in SUPPORTED_FEATURE_CONTRACTS if set(c) == set(actual)),
        list(MODEL_FEATURES),
    )
    forbidden = sorted(set(actual) & LEAKAGE_FEATURES)
    if forbidden:
        raise RuntimeError(
            f"Model contains post-departure / target fields: {forbidden}"
        )

    missing_in_api = sorted(set(actual) - set(expected))
    missing_in_model = sorted(set(expected) - set(actual))
    if missing_in_api or missing_in_model or len(actual) != len(set(actual)):
        raise RuntimeError(
            "API/model feature contract mismatch: "
            f"model_only={missing_in_api}, api_only={missing_in_model}, "
            f"duplicate_model_fields={len(actual) != len(set(actual))}. "
            "Update schemas.py for the official specification and retrain if needed."
        )

    classes = getattr(model, "classes_", None)
    if classes is None:
        raise RuntimeError("Model is missing classes_ (cannot map to categories)")
    unknown = sorted({int(c) for c in classes} - set(CLASS_LABELS))
    if unknown:
        raise RuntimeError(
            f"Model classes {unknown} have no category name in CLASS_LABELS"
        )
