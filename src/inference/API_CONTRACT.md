# API contract (PROVISIONAL — MUST be checked against the official evaluator specification)

The source project's actual API specification was **not provided**. This package
preserves the existing batch envelope and response structure; these are NOT
guaranteed to be what the centralized evaluator expects.

## Request: POST /classify

- JSON `Content-Type: application/json`
- Exactly one top-level key: `flights`
- `flights`: nonempty list (max 1000) of objects, each including **all**:
  - `YEAR`: integer, 1900..2100
  - `MONTH`: integer, 1..12
  - `DAY_OF_MONTH`: integer, valid calendar day
  - `CRS_DEP_TIME`: integer HHMM (e.g. 1430, not a string)
  - `DISTANCE`: numeric, positive, <= 50000
  - `OP_UNIQUE_CARRIER`: 2-3 uppercase alphanumeric characters
  - `ORIGIN_AIRPORT_ID`: positive integer
  - `DEST_AIRPORT_ID`: positive integer
- No extra keys, nulls, numeric strings or post-departure fields.

```json
{
  "flights": [{
    "YEAR": 2025, "MONTH": 6, "DAY_OF_MONTH": 15,
    "CRS_DEP_TIME": 1430, "DISTANCE": 600.0,
    "OP_UNIQUE_CARRIER": "AA", "ORIGIN_AIRPORT_ID": 10135,
    "DEST_AIRPORT_ID": 10397
  }]
}
```

## Success response: 200 JSON

```json
{
  "predictions": [{
    "predicted_delay_class": 1,
    "probabilities": {"0": 0.2, "1": 0.8}
  }]
}
```

- The number of predictions must match the number of input flights.
- Probabilities are finite numbers in [0,1], sum to 1, and include the predicted class.
- Labels can be different integers depending on the trained model.

## Errors

- 422: malformed JSON, invalid shape/types/values, extra or missing fields.
  Uses FastAPI's default `{"detail": [...]}` response. FastAPI may include the rejected input value in the validation details; do not log sensitive payloads.
- 500: model inference or output contract violation, generic `{"detail": "Inference failed"}`.
- Startup fails if the loaded model features do not match this schema.

## Before submitting to the centralized evaluator

1. Compare the **official** JSON request envelope and case-sensitive feature names.
2. Compare single-flight vs batch semantics and the permitted data types.
3. Compare response keys, list vs object, class label conventions and errors.
4. Update `schemas.py`, these examples and `tests/test_api.py` to match the spec.
5. Run `python -m pytest -q`, then the Docker smoke test.
6. If the real saved model uses additional/different features, update the
   schema and retrain if necessary: `assert_model_contract` intentionally
   refuses to serve a model with a mismatched feature set.
7. Audit model features and any engineered features for pre-departure availability;
   a blacklist is not a substitute for a full feature provenance audit.
