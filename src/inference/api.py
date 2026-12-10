"""HTTP layer. The MLflow model is loaded once, not on each request."""

import logging
import re
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone

from fastapi import FastAPI, HTTPException, Request
from pydantic import ValidationError

from src.inference.contract import assert_model_contract
from src.inference.model_loader import load_registered_model
from src.inference.predict import predict_flights
from src.inference.prediction_log import PredictionLogger
from src.inference.schemas import ClassifyRequest, ClassifyResponse

logger = logging.getLogger(__name__)

REQUEST_ID_HEADER = "X-Request-ID"
# A client-supplied id is reused only if it is short and safe to store/log.
_VALID_REQUEST_ID = re.compile(r"[A-Za-z0-9._-]{1,64}")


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
    """Give every request an id (returned in X-Request-ID) and a UTC timestamp."""
    incoming = request.headers.get(REQUEST_ID_HEADER, "")
    request_id = incoming if _VALID_REQUEST_ID.fullmatch(incoming) else uuid.uuid4().hex
    request.state.request_id = request_id
    request.state.received_at = datetime.now(timezone.utc)
    response = await call_next(request)
    response.headers[REQUEST_ID_HEADER] = request_id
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

    _log_predictions(request, flights, response.classifications)
    return response


def _log_predictions(request: Request, flights: list[dict], labels: list[str]):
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
        )
    except Exception:
        logger.exception("Could not queue predictions for the prediction log")
