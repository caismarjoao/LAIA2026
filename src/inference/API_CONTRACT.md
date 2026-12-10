# API contract — `POST /classify`

Implements the inference endpoint required by the assignment specification
**mlops_project_flight.v1.1** (section 3.B). Code: [`schemas.py`](schemas.py),
[`predict.py`](predict.py), [`api.py`](api.py).

## Request

`Content-Type: application/json`, body is a JSON object with an `instances` array.
Each instance is a **raw BTS flight record** using the original BTS column names.

```json
{
  "instances": [
    {
      "FL_DATE": "2025-05-15",
      "OP_UNIQUE_CARRIER": "AA",
      "TAIL_NUM": "N101NN",
      "OP_CARRIER_FL_NUM": 1234,
      "ORIGIN_AIRPORT_ID": 12892,
      "DEST_AIRPORT_ID": 13303,
      "CRS_DEP_TIME": 830,
      "DISTANCE": 2342.0
    },
    {
      "FL_DATE": "2025-05-16",
      "OP_UNIQUE_CARRIER": "DL",
      "...": "..."
    }
  ]
}
```

### Fields used by the model

| Field | Type | Rule | If missing / null |
|---|---|---|---|
| `FL_DATE` | date string | `YYYY-MM-DD` or `M/D/YYYY[ hh:mm:ss AM]` | **422**, unless `YEAR`, `MONTH`, `DAY_OF_MONTH` are sent |
| `OP_UNIQUE_CARRIER` | string | 1–10 chars, upper-cased | imputed (`UNKNOWN`) |
| `TAIL_NUM` | string | 1–20 chars, upper-cased | imputed (`UNKNOWN`) |
| `OP_CARRIER_FL_NUM` | integer | > 0 | imputed (median) |
| `ORIGIN_AIRPORT_ID` | integer | > 0 | imputed (`UNKNOWN`) |
| `DEST_AIRPORT_ID` | integer | > 0 | imputed (`UNKNOWN`) |
| `CRS_DEP_TIME` | integer HHMM | 0000–2359, minutes < 60 | imputed (median) |
| `DISTANCE` | number | > 0, ≤ 50000 | imputed (median) |

`YEAR`, `QUARTER`, `MONTH`, `DAY_OF_MONTH` and `DAY_OF_WEEK` (Monday = 1) are
**derived from `FL_DATE`**. If they are also sent, `FL_DATE` takes precedence.

### Input handling rules

- **Extra fields are ignored**, not rejected. Raw BTS records contain columns the
  model does not use (`ORIGIN`, `CRS_ARR_TIME`, ...). Only the 12 features in
  `MODEL_FEATURES` are passed to the model, so post-departure fields such as
  `DEP_DELAY` or `ARR_DELAY` can never reach it, even if sent.
- **Unseen categorical values** (new carrier, airport or tail number) are accepted;
  the encoders handle them (`handle_unknown`).
- **Missing values** (absent key, `null` or `""`) are imputed by the trained pipeline.
- **Numeric strings are coerced** (`"1430"` → `1430`); non-numeric text is rejected.
- **Batch size**: 0 to 10 000 instances per request. An empty array is valid.

## Success response: `200`

```json
{
  "classifications": ["moderate_delay", "on_time"]
}
```

- Exactly **one category per instance, in the same order** as the input.
- Possible values: `on_time`, `moderate_delay`, `severe_delay`.

| Category | Arrival delay | Model class |
|---|---|---|
| `on_time` | < 15 min | 0 |
| `moderate_delay` | ≥ 15 and < 60 min | 1 |
| `severe_delay` | ≥ 60 min | 2 |

## Errors

| Status | When | Body |
|---|---|---|
| **422** | Malformed JSON, missing `instances`, `instances` not a list, more than 10 000 instances, a record that is not an object, invalid value (bad date, negative distance, invalid HHMM, wrong type), no date information | FastAPI validation error. `detail[].loc` points to the record and field, e.g. `["body", "instances", 3, "DISTANCE"]` |
| **500** | Inference failure or invalid model output (unknown class, wrong count) | `{"detail": "Inference failed"}` |

If one instance is invalid the whole request is rejected with 422, so that the
response always has one classification per input record.

## Startup checks

The API loads the model with alias `champion` from the MLflow Model Registry
(`MODEL_NAME`, `MODEL_ALIAS`) and refuses to start
([`contract.py`](contract.py)) if:

- the model's features differ from `MODEL_FEATURES`;
- the model uses post-departure / target fields;
- the model has a class without a category name.

## Request id

Every response carries an `X-Request-ID` header. If the client sends an
`X-Request-ID` (1–64 characters from `A-Z a-z 0-9 . _ -`), it is reused;
otherwise a new random id is generated. The response body is not changed.

## Prediction log

Each classified flight is stored in a SQLite database
([`prediction_log.py`](prediction_log.py)) to be joined later with the delayed
ground truth: `request_id`, `instance_index`, `received_at` (UTC), model name,
alias and version, the prediction, the flight key (`fl_date`,
`op_unique_carrier`, `op_carrier_fl_num`, `origin_airport_id`,
`dest_airport_id`, `crs_dep_time`) and the exact features sent to the model.

- Enabled by `PREDICTION_LOG_PATH` (set in the Docker image to
  `/app/logs/predictions.db`, on a persistent volume). Unset = disabled.
- Non-blocking: the endpoint only queues the request; a background thread
  writes in batches. If the queue is full or a write fails, the records are
  dropped and logged, and `/classify` still answers normally.
- Requests rejected with 422 or 500 are not logged (there is no prediction).
- Retention: rows older than `PREDICTION_LOG_RETENTION_DAYS` (default 180,
  `0` = keep everything) are deleted at startup and once a day.

## Other endpoints

- `GET /health` → `{"status": "ok", "model": {"name", "alias", "version"}}`
- `GET /features` → features expected by the loaded model

## Verification

```bash
python -m pytest -q                                              # unit + contract tests
INFERENCE_URL=http://10.17.0.220:8080 python -m scripts.smoke_test  # deployed endpoint (VPN)
```
