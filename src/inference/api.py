"""HTTP layer. The MLflow model is loaded once, not on each request."""

import json
import logging
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone

from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from src.inference.contract import assert_model_contract
from src.inference.model_loader import load_registered_model
from src.inference.predict import predict_flights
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
    assert_model_contract(model)
    app.state.model, app.state.model_info = model, info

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


app = FastAPI(
    title="Flight Delay Classification API", version="1.1.0", lifespan=lifespan
)


@app.middleware("http")
async def request_context(request: Request, call_next):
    """Give every request an id (returned in X-Request-ID) and a UTC timestamp.

    An endpoint may replace the id with the one sent in the body (the
    leaderboard's request_id); the header then returns that one.
    """
    incoming = request.headers.get(REQUEST_ID_HEADER, "")
    request.state.request_id = clean_request_id(incoming) or uuid.uuid4().hex
    request.state.received_at = datetime.now(timezone.utc)
    response = await call_next(request)
    response.headers[REQUEST_ID_HEADER] = request.state.request_id
    return response


@app.get("/health")
def health(request: Request):
    return {"status": "ok", "model": request.app.state.model_info}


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
        labels = predict_flights(request.app.state.model, flights)
        # Explicit output validation. Invalid model output is a SERVER error.
        response = ClassifyResponse(classifications=labels)
        if len(response.classifications) != len(flights):
            raise ValueError("Wrong output count")
    except (ValueError, TypeError, RuntimeError, ValidationError):
        logger.exception("Inference or response validation failed")
        raise HTTPException(status_code=500, detail="Inference failed")

    _log_predictions(request, flights, response.classifications, payload.mode)
    return response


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
        return {"status": "rejected"}

    request.state.request_id = payload.request_id
    prediction_logger = request.app.state.prediction_logger
    if prediction_logger is None:
        logger.warning(
            "Labels for request %s (%s) not stored: prediction log disabled",
            payload.request_id,
            payload.mode,
        )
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
        return JSONResponse(status_code=503, content={"status": "retry later"})

    logger.info(
        "Labels for request %s (%s): %d stored, %d already present",
        payload.request_id,
        payload.mode,
        stored,
        duplicates,
    )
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
