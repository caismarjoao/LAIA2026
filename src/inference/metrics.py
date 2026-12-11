"""Prometheus metrics of the inference API, scraped from GET /metrics.

Operational metrics (every endpoint):
- http_requests_total{endpoint, method, status}
- http_request_duration_seconds{endpoint}            (histogram)

Prediction metrics (/classify):
- classify_batch_size                                (histogram, flights/request)
- predictions_total{category, mode}                  (predicted classes)
- classify_errors_total{type}                        (validation | inference)

Delayed labels (/labels):
- labels_deliveries_total{status, mode}              received | duplicate |
                                                     rejected | failed | not_stored
- labels_received_total{category, mode}              (true classes, once per request)

Model:
- model_info{name, alias, version} = 1               (the model being served)

Lookup of features from other flights (only when the model uses them, #67):
- lookup_duration_seconds                            (histogram, per request)
- lookup_missing_days_total                          (flight dates not in the
                                                     store: features fall back)

Label values are kept to small, fixed sets so the number of time series stays
bounded: `endpoint` is the route template (unknown paths become "unmatched")
and `mode` is "live", "sandbox", "smoke" (post-deploy smoke test) or "unknown".

The API runs as a single uvicorn process, so the default registry is enough
(no prometheus_client multiprocess mode). It also exports the process_* metrics
(CPU, memory, open files) on Linux.
"""

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    REGISTRY,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

# "smoke": the post-deploy smoke test (deploy/smoke_test.py, #76).
_KNOWN_MODES = {"live", "sandbox", "smoke"}

# Latency of a CPU-bound sklearn batch: a few ms for 1 flight, seconds for 10k.
_LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30)
# Up to MAX_INSTANCES (10 000) flights per request.
_BATCH_BUCKETS = (1, 5, 10, 25, 50, 100, 250, 500, 1000, 2500, 5000, 10000)

HTTP_REQUESTS = Counter(
    "http_requests_total",
    "HTTP requests by endpoint, method and status code.",
    ["endpoint", "method", "status"],
)
HTTP_LATENCY = Histogram(
    "http_request_duration_seconds",
    "Time to answer an HTTP request, in seconds.",
    ["endpoint"],
    buckets=_LATENCY_BUCKETS,
)
BATCH_SIZE = Histogram(
    "classify_batch_size",
    "Number of flights in each /classify request.",
    buckets=_BATCH_BUCKETS,
)
PREDICTIONS = Counter(
    "predictions_total",
    "Predicted delay categories returned by /classify.",
    ["category", "mode"],
)
CLASSIFY_ERRORS = Counter(
    "classify_errors_total",
    "Failed /classify requests: validation (422) or inference (500).",
    ["type"],
)
LABEL_DELIVERIES = Counter(
    "labels_deliveries_total",
    "Deliveries received on /labels, by outcome (failed = 503, retried later).",
    ["status", "mode"],
)
LABELS_RECEIVED = Counter(
    "labels_received_total",
    "True delay categories delivered to /labels.",
    ["category", "mode"],
)
MODEL_INFO = Gauge(
    "model_info",
    "Model currently served (value is always 1).",
    ["name", "alias", "version"],
)
LOOKUP_LATENCY = Histogram(
    "lookup_duration_seconds",
    "Time to compute the features from other flights for one /classify request.",
    buckets=_LATENCY_BUCKETS,
)
LOOKUP_MISSING_DAYS = Counter(
    "lookup_missing_days_total",
    "Days needed by /classify that are not in the lookup store (features fall back).",
)


def mode_label(mode: str | None) -> str:
    return mode if mode in _KNOWN_MODES else "unknown"


def set_model_info(info: dict) -> None:
    """Expose only the model being served (a reload replaces the old series)."""
    MODEL_INFO.clear()
    MODEL_INFO.labels(
        name=str(info.get("name", "")),
        alias=str(info.get("alias") or ""),
        version=str(info.get("version", "")),
    ).set(1)


def observe_request(endpoint: str, method: str, status: int, seconds: float) -> None:
    HTTP_REQUESTS.labels(endpoint=endpoint, method=method, status=str(status)).inc()
    HTTP_LATENCY.labels(endpoint=endpoint).observe(seconds)


def observe_predictions(categories: list[str], mode: str | None) -> None:
    BATCH_SIZE.observe(len(categories))
    _count(PREDICTIONS, categories, mode_label(mode))


def observe_lookup(seconds: float, missing_days: int) -> None:
    LOOKUP_LATENCY.observe(seconds)
    LOOKUP_MISSING_DAYS.inc(missing_days)


def observe_classify_error(error_type: str) -> None:
    CLASSIFY_ERRORS.labels(type=error_type).inc()


def observe_labels(status: str, mode: str | None, categories: list[str] = ()) -> None:
    mode = mode_label(mode)
    LABEL_DELIVERIES.labels(status=status, mode=mode).inc()
    _count(LABELS_RECEIVED, categories, mode)


def _count(counter: Counter, categories, mode: str) -> None:
    totals: dict[str, int] = {}
    for category in categories:
        totals[category] = totals.get(category, 0) + 1
    for category, total in totals.items():
        counter.labels(category=category, mode=mode).inc(total)


def render() -> tuple[bytes, str]:
    """Body and content type of the /metrics response."""
    return generate_latest(REGISTRY), CONTENT_TYPE_LATEST
