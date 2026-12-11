# API contract — `POST /classify` and `POST /labels`

Implements the inference endpoint required by the assignment specification
**mlops_project_flight.v1.1** (section 3.B). Code: [`schemas.py`](schemas.py),
[`predict.py`](predict.py), [`api.py`](api.py).

## Request

`Content-Type: application/json`, body is a JSON object with an `instances` array.
Each instance is a **raw BTS flight record** using the original BTS column names.
The leaderboard also sends `request_id` and `mode` (`"live"` or `"sandbox"`);
both are optional (see [Request id](#request-id)).

```json
{
  "request_id": "6f1c0a4e-5d0b-4f0e-9a52-1c5b0f6f9a11",
  "mode": "live",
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
  model does not use (`ORIGIN`, `CRS_ARR_TIME`, ...). Only an allowlist reaches
  the model: the 8 fields of `MODEL_FEATURES` (table above) plus the calendar
  columns derived from `FL_DATE` that models trained before #51 still expect
  (`LEGACY_MODEL_FEATURES`). The model then uses exactly its own
  `feature_names_in_`, so post-departure fields such as `DEP_DELAY` or
  `ARR_DELAY` can never reach it, even if sent.
- **Features from other flights** (previous leg of the aircraft, recent arrivals
  and departures at the origin, #54/#55) are never read from the request. If the
  model uses them, the API computes them from the BTS download with the same
  functions as training, using only flights whose outcome was known one hour
  before each flight's `CRS_DEP_TIME`, never the flight itself
  ([`lookup.py`](lookup.py), [`docs/features.md`](../../docs/features.md#inferência-com-o-lookup-issue-67)).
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

- the model's features differ from `MODEL_FEATURES` (or, for a champion trained
  before #51, from `LEGACY_MODEL_FEATURES`), apart from features from other
  flights;
- the model uses features from other flights and there is no lookup store
  (`LOOKUP_STORE_PATH`), or the store does not compute one of them;
- the model uses post-departure / target fields;
- the model has a class without a category name.

## Request id

Every response carries an `X-Request-ID` header with the id under which the
request was logged. It is, in order of preference:

1. the `request_id` in the `/classify` body (the leaderboard's id, which
   `/labels` refers to later);
2. the `X-Request-ID` header sent by the client;
3. a new random id.

Only ids of 1–64 characters from `A-Z a-z 0-9 . _ -` are used. Anything else
(and an unknown `mode`) is treated as missing and **never causes a 422**. The
response body is not changed.

## Prediction log

Each classified flight is stored in a SQLite database
([`prediction_log.py`](prediction_log.py)) to be joined later with the delayed
ground truth: `request_id`, `instance_index`, `received_at` (UTC), `mode`,
model name, alias and version, the prediction, the flight key (`fl_date`,
`op_unique_carrier`, `op_carrier_fl_num`, `origin_airport_id`,
`dest_airport_id`, `crs_dep_time`) and the exact features sent to the model.

- Enabled by `PREDICTION_LOG_PATH` (set in the Docker image to
  `/app/logs/predictions.db`, on a persistent volume). Unset = disabled.
- Non-blocking: the endpoint only queues the request; a background thread
  writes in batches. If the queue is full or a write fails, the records are
  dropped and logged, and `/classify` still answers normally.
- Requests rejected with 422 or 500 are not logged (there is no prediction).
- Retention: rows older than `PREDICTION_LOG_RETENTION_DAYS` (default 180,
  `0` = keep everything) are deleted at startup and once a day, in both tables
  (`predictions` and `labels`).
- A database created before the `mode` column existed is migrated at startup.

## `POST /labels`

After a request is scored, the leaderboard sends its true labels and the
post-flight outcomes to the same URL with `/classify` replaced by `/labels`
(live: the day after the last flight date of the request; sandbox: right after
the answer).

```json
{
  "request_id": "6f1c0a4e-5d0b-4f0e-9a52-1c5b0f6f9a11",
  "mode": "live",
  "labels": ["on_time", "severe_delay"],
  "outcomes": [
    {"DEP_TIME": 851, "DEP_DELAY": -5.0, "ARR_DELAY": -11.0, "CARRIER_DELAY": null, "...": "..."},
    {"DEP_TIME": 1832, "DEP_DELAY": 97.0, "ARR_DELAY": 88.0, "LATE_AIRCRAFT_DELAY": 82.0, "...": "..."}
  ]
}
```

`labels` and `outcomes` have one element per instance of the original request,
in the same order. Outcome fields: `DEP_TIME`, `WHEELS_OFF`, `WHEELS_ON`,
`ARR_TIME` (int, local hhmm), `DEP_DELAY`, `TAXI_OUT`, `TAXI_IN`, `ARR_DELAY`,
`ACTUAL_ELAPSED_TIME`, `AIR_TIME` and the five `*_DELAY` causes (float,
minutes; the causes are null unless `ARR_DELAY` ≥ 15).

They are stored in the `labels` table of the same database, one row per
instance: `request_id`, `instance_index`, `received_at`, `mode`, `label`, one
typed column per outcome field and `outcome_json` (the outcome as received).
Join with the predictions on `(request_id, instance_index)`:

```sql
SELECT p.mode, p.op_unique_carrier, p.prediction, l.label, l.arr_delay
FROM predictions p JOIN labels l USING (request_id, instance_index)
WHERE p.mode = 'live';
```

| Delivery | Status | Body |
|---|---|---|
| Valid, stored | 200 | `{"status": "received"}` |
| Same `request_id` delivered again | 200 | `{"status": "received"}`; nothing is duplicated (`UNIQUE (request_id, instance_index)`, first delivery kept) |
| Invalid (bad JSON, missing/unsafe `request_id`, unknown label, `labels` and `outcomes` of different length) | 200 | `{"status": "rejected"}`; a warning with the reason is logged. Resending the same body would not fix it |
| Valid, but the database cannot be written | 503 | `{"status": "retry later"}`, so the leaderboard retries (up to 5 times) |
| Prediction log disabled (`PREDICTION_LOG_PATH` unset) | 200 | `{"status": "received"}`, with a warning |

An outcome value that is not a number is stored as `NULL` in its column (the
raw value stays in `outcome_json`) instead of rejecting the whole delivery.

## Other endpoints

- `GET /health` → `{"status": "ok", "model": {"name", "alias", "version"}, "lookup": null | {"history", "lead_minutes", "first_date", "last_date"}}`
- `GET /features` → features expected by the loaded model
- `GET /metrics` → Prometheus metrics (text format), described below

## Prometheus metrics (`GET /metrics`)

Defined in [`metrics.py`](metrics.py), for Prometheus to scrape.

| Metric | Type | Labels | Meaning |
|---|---|---|---|
| `http_requests_total` | counter | `endpoint`, `method`, `status` | Requests answered |
| `http_request_duration_seconds` | histogram | `endpoint` | Time to answer |
| `classify_batch_size` | histogram | — | Flights per `/classify` request |
| `predictions_total` | counter | `category`, `mode` | Predicted classes |
| `classify_errors_total` | counter | `type` = `validation` (422) / `inference` (500) | Failed `/classify` requests |
| `labels_deliveries_total` | counter | `status` = `received` / `duplicate` / `rejected` / `failed` / `not_stored`, `mode` | `/labels` deliveries |
| `labels_received_total` | counter | `category`, `mode` | True classes delivered (a repeated delivery is counted once) |
| `model_info` | gauge (= 1) | `name`, `alias`, `version` | Model being served |
| `process_*` | — | — | CPU, memory and open files of the API process (Linux) |

- `endpoint` is the route template (`/classify`, `/labels`, ...); unknown paths
  are grouped as `unmatched`, and scrapes of `/metrics` are not counted.
- `mode` is `live`, `sandbox`, `smoke` (the post-deploy smoke test,
  `deploy/smoke_test.py`) or `unknown` (no or unrecognised `mode`), so sandbox
  and smoke traffic can be excluded from live dashboards.

Examples (PromQL):

```promql
sum by (category) (rate(predictions_total{mode="live"}[1h]))                  # predicted class mix
histogram_quantile(0.95, sum by (le) (rate(http_request_duration_seconds_bucket{endpoint="/classify"}[5m])))
sum(rate(http_requests_total{endpoint="/classify", status=~"5.."}[5m]))        # server errors
```

## Verification

```bash
python -m pytest -q                                              # unit + contract tests
INFERENCE_URL=http://10.17.0.220:8080 python -m scripts.smoke_test  # deployed endpoint (VPN)
```
