"""HTTP layer. The MLflow model is loaded once, not on each request."""

import json
import logging
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone

from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, Response
from pydantic import ValidationError

from src.inference import metrics
from src.inference.contract import assert_model_contract
from src.inference.lookup import FlightLookup
from src.inference.model_loader import load_registered_model
from src.inference.predict import add_lookup_features, predict_flights
from src.inference.prediction_log import PredictionLogger
from src.inference.schemas import (
    ClassifyRequest,
    ClassifyResponse,
    LabelsRequest,
    clean_request_id,
)

logger = logging.getLogger(__name__)

REQUEST_ID_HEADER = "X-Request-ID"
# How much of an invalid /labels body is copied to the log.
_MAX_LOGGED_BODY = 500


@asynccontextmanager
async def lifespan(app: FastAPI):
    model, info = load_registered_model()
    # A wrong or leaky model must NOT be served.
    lookup_features = assert_model_contract(model)
    app.state.lookup = _open_lookup(lookup_features)
    app.state.lookup_features = lookup_features
    app.state.model, app.state.model_info = model, info
    metrics.set_model_info(info)

    # Disabled when PREDICTION_LOG_PATH is not set (e.g. unit tests, local runs).
    prediction_logger = PredictionLogger.from_env()
    if prediction_logger is not None and not prediction_logger.start():
        prediction_logger = None
    app.state.prediction_logger = prediction_logger
    try:
        yield
    finally:
        if prediction_logger is not None:
            prediction_logger.close()


def _open_lookup(features: list[str]) -> FlightLookup | None:
    """The lookup store, only if the model uses features from other flights.

    Without the store every flight would look like one with no other flights
    (counts 0, values imputed), which the model rarely saw in training, so the
    API refuses to start instead (the deploy health check then rolls back).
    """
    if not features:
        return None
    lookup = FlightLookup.from_env()
    if lookup is None:
        raise RuntimeError(
            f"The model uses features from other flights {features}, but there is "
            "no lookup store (LOOKUP_STORE_PATH, built by the Train workflow)"
        )
    missing = sorted(set(features) - set(lookup.feature_names))
    if missing:
        raise RuntimeError(f"The lookup store does not compute {missing}")
    logger.info("Lookup store: %s", lookup.describe())
    return lookup


app = FastAPI(
    title="Flight Delay Classification API", version="1.1.0", lifespan=lifespan
)


@app.middleware("http")
async def request_context(request: Request, call_next):
    """Request id, UTC timestamp and Prometheus metrics of every request.

    The id is returned in X-Request-ID. An endpoint may replace it with the one
    sent in the body (the leaderboard's request_id); the header then returns
    that one.
    """
    incoming = request.headers.get(REQUEST_ID_HEADER, "")
    request.state.request_id = clean_request_id(incoming) or uuid.uuid4().hex
    request.state.received_at = datetime.now(timezone.utc)
    started = time.perf_counter()
    status = 500  # if the endpoint raises, the client gets a 500
    try:
        response = await call_next(request)
        status = response.status_code
    finally:
        _observe_request(request, status, time.perf_counter() - started)
    response.headers[REQUEST_ID_HEADER] = request.state.request_id
    return response


def _observe_request(request: Request, status: int, seconds: float) -> None:
    # Route template, not the raw path: unknown paths must not create series.
    route = request.scope.get("route")
    endpoint = getattr(route, "path", None) or "unmatched"
    if endpoint == "/metrics":
        return  # the scraper's own requests are not traffic
    metrics.observe_request(endpoint, request.method, status, seconds)
    if endpoint == "/classify":
        if status == 422:
            metrics.observe_classify_error("validation")
        elif status >= 500:
            metrics.observe_classify_error("inference")


@app.get("/metrics", include_in_schema=False)
def prometheus_metrics():
    body, content_type = metrics.render()
    return Response(content=body, media_type=content_type)


@app.get("/health")
def health(request: Request):
    lookup = request.app.state.lookup
    return {
        "status": "ok",
        "model": request.app.state.model_info,
        "lookup": lookup.describe() if lookup is not None else None,
    }


@app.get("/features")
def features(request: Request):
    return {"required_features": list(request.app.state.model.feature_names_in_)}


@app.post("/classify", response_model=ClassifyResponse)
def classify(payload: ClassifyRequest, request: Request):
    # FastAPI/Pydantic returns 422 before this function for malformed input.
    if payload.request_id:
        # The leaderboard's id: /labels refers to it, so it is the join key.
        request.state.request_id = payload.request_id
    flights = [instance.to_model_features() for instance in payload.instances]
    try:
        flights = _with_lookup_features(request.app.state, flights)
        labels = predict_flights(request.app.state.model, flights)
        # Explicit output validation. Invalid model output is a SERVER error.
        response = ClassifyResponse(classifications=labels)
        if len(response.classifications) != len(flights):
            raise ValueError("Wrong output count")
    except (ValueError, TypeError, RuntimeError, ValidationError, OSError):
        # OSError: the lookup store could not be read.
        logger.exception("Inference or response validation failed")
        # Logged above; the client only gets the generic 500.
        raise HTTPException(status_code=500, detail="Inference failed") from None

    metrics.observe_predictions(response.classifications, payload.mode)
    _log_predictions(request, flights, response.classifications, payload.mode)
    return response


def _with_lookup_features(state, flights: list[dict]) -> list[dict]:
    """Flights plus the features from other flights, if the model uses them."""
    if state.lookup is None or not flights:
        return flights
    started = time.perf_counter()
    flights = add_lookup_features(state.lookup, state.lookup_features, flights)
    stats = state.lookup.last_stats
    metrics.observe_lookup(time.perf_counter() - started, stats.get("days_missing", 0))
    if stats.get("days_missing"):
        logger.warning("Lookup: %s day(s) not in the store", stats["days_missing"])
    return flights


def _log_predictions(
    request: Request, flights: list[dict], labels: list[str], mode: str | None
):
    """Queue the predictions for the persistent log. Never fails the request."""
    prediction_logger = request.app.state.prediction_logger
    if prediction_logger is None:
        return
    try:
        prediction_logger.log(
            request_id=request.state.request_id,
            received_at=request.state.received_at,
            model_info=request.app.state.model_info,
            feature_names=list(request.app.state.model.feature_names_in_),
            flights=flights,
            predictions=labels,
            mode=mode,
        )
    except Exception:
        logger.exception("Could not queue predictions for the prediction log")


@app.post("/labels")
async def labels(request: Request):
    """True labels and post-flight outcomes of an already scored request.

    The leaderboard counts anything other than HTTP 200 as a failed delivery
    and retries it later (up to 5 attempts). So:
    - valid delivery stored (or already stored: idempotent) -> 200 "received";
    - invalid delivery -> logged and 200 "rejected", since resending the same
      body cannot fix it;
    - valid delivery that could not be written -> 503, so it is retried.
    """
    body = await request.body()
    try:
        payload = LabelsRequest.model_validate(json.loads(body))
    except (ValueError, ValidationError) as exc:  # JSONDecodeError is a ValueError
        _log_invalid_labels(body, exc)
        metrics.observe_labels("rejected", mode=None)
        return {"status": "rejected"}

    request.state.request_id = payload.request_id
    prediction_logger = request.app.state.prediction_logger
    if prediction_logger is None:
        logger.warning(
            "Labels for request %s (%s) not stored: prediction log disabled",
            payload.request_id,
            payload.mode,
        )
        metrics.observe_labels("not_stored", payload.mode, payload.labels)
        return {"status": "received"}

    try:
        stored, duplicates = await run_in_threadpool(
            prediction_logger.log_labels,
            request_id=payload.request_id,
            mode=payload.mode,
            received_at=request.state.received_at,
            labels=list(payload.labels),
            outcomes=payload.outcomes,
        )
    except Exception:
        logger.exception("Could not store labels for request %s", payload.request_id)
        metrics.observe_labels("failed", payload.mode)
        return JSONResponse(status_code=503, content={"status": "retry later"})

    logger.info(
        "Labels for request %s (%s): %d stored, %d already present",
        payload.request_id,
        payload.mode,
        stored,
        duplicates,
    )
    # A repeated delivery is counted, but its labels only once.
    if stored:
        metrics.observe_labels("received", payload.mode, payload.labels)
    else:
        metrics.observe_labels("duplicate", payload.mode)
    return {"status": "received"}


def _log_invalid_labels(body: bytes, exc: Exception) -> None:
    if isinstance(exc, ValidationError):
        reason = "; ".join(
            f"{'.'.join(map(str, err['loc'])) or 'body'}: {err['msg']}"
            for err in exc.errors()[:5]
        )
    else:
        reason = f"invalid JSON ({exc})"
    logger.warning(
        "Invalid /labels delivery ignored: %s. Body starts with: %r",
        reason,
        body[:_MAX_LOGGED_BODY].decode("utf-8", "replace"),
    )
