# API contract (PROVISIONAL — verify against the official evaluator specification)

This document describes the **current** FastAPI `/classify` implementation. The official evaluator contract has not yet been provided, so the request and response formats are not guaranteed to match it.

## Request: POST /classify

- JSON `Content-Type: application/json`
- Exactly one top-level key: `flights`
- `flights`: nonempty list (maximum 1000) of flight objects, each containing **all 12 fields**:
  - `YEAR`: integer, 1900..2100
  - `QUARTER`: integer, 1..4, consistent with `MONTH`
  - `MONTH`: integer, 1..12
  - `DAY_OF_MONTH`: integer, valid calendar day
  - `DAY_OF_WEEK`: integer, 1..7 (Monday=1), consistent with the date
  - `OP_CARRIER_FL_NUM`: positive integer
  - `CRS_DEP_TIME`: integer HHMM, 0000..2359, valid minutes
  - `DISTANCE`: positive number, <= 50000
  - `OP_UNIQUE_CARRIER`: 2–3 uppercase alphanumeric characters
  - `TAIL_NUM`: nonempty string, maximum 20 characters
  - `ORIGIN_AIRPORT_ID`: positive integer
  - `DEST_AIRPORT_ID`: positive integer
- Missing or extra fields, nulls, incorrectly typed values and post-departure fields are rejected.

```json
{
  "flights": [{
    "YEAR": 2025, "QUARTER": 2, "MONTH": 6, "DAY_OF_MONTH": 15,
    "DAY_OF_WEEK": 7, "OP_CARRIER_FL_NUM": 1234,
    "CRS_DEP_TIME": 1430, "DISTANCE": 600.0,
    "OP_UNIQUE_CARRIER": "AA", "TAIL_NUM": "N123AA",
    "ORIGIN_AIRPORT_ID": 10135, "DEST_AIRPORT_ID": 10397
  }]
}
```

## Success response: 200 JSON

```json
{
  "predictions": [{
    "predicted_delay_class": 2,
    "probabilities": {"0": 0.12, "1": 0.23, "2": 0.65}
  }]
}
```

- One prediction per input flight, in the same order.
- `predicted_delay_class` is an integer; the classes depend on the trained model.
- Probabilities are finite values between 0 and 1, sum to approximately 1 and include the predicted class.
- Example probabilities are illustrative.

## Errors

- **422**: malformed JSON, invalid values/types, missing or extra fields.
- **500**: inference failure or invalid model output (`{"detail": "Inference failed"}`).
- **Startup failure**: the model cannot be loaded or its features do not match the API schema.

## Model and data leakage

- The API loads the approved (`champion`) pipeline from MLflow. Its preprocessing runs automatically during inference.
- Only pre-departure features may be used. `TAIL_NUM` must be verified as available at prediction time; otherwise the input contract and model need revising.

## Before external evaluation

1. Confirm exact input fields, JSON structure and response keys in the **official** specification.
2. Check that all 12 model features are allowed and available before departure.
3. Run `python -m pytest -q` and test `POST /classify` with the Docker API.
