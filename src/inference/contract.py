"""Fail fast if the shipped model and the published API contract disagree.

The allowlist (FlightInput fields) is the critical anti-leakage mechanism:
the endpoint cannot consume any other flight attributes.
"""

from src.inference.schemas import FlightInput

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
    expected = list(FlightInput.model_fields)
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
