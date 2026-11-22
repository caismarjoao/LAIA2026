"""HTTP layer. The MLflow model is loaded once, not on each request."""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from pydantic import ValidationError

from src.inference.contract import assert_model_contract
from src.inference.model_loader import load_registered_model
from src.inference.predict import predict_flights
from src.inference.schemas import ClassifyRequest, ClassifyResponse

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    model, info = load_registered_model()
    # A wrong or leaky model must NOT be served.
    assert_model_contract(model)
    app.state.model, app.state.model_info = model, info
    yield


app = FastAPI(
    title="Flight Delay Classification API", version="1.1.0", lifespan=lifespan
)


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
        return response
    except (ValueError, TypeError, RuntimeError, ValidationError):
        logger.exception("Inference or response validation failed")
        raise HTTPException(status_code=500, detail="Inference failed")
