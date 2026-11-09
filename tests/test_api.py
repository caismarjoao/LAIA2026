"""HTTP contract tests. No Docker or MLflow server needed."""

import numpy as np
import pytest
from fastapi.testclient import TestClient

import src.inference.api as api_module
from src.inference.contract import assert_model_contract
from src.inference.schemas import FlightInput

FLIGHT = {
    "YEAR": 2025,
    "MONTH": 6,
    "DAY_OF_MONTH": 15,
    "DAY_OF_WEEK": 7,
    "QUARTER": 2,
    "CRS_DEP_TIME": 1430,
    "DISTANCE": 600.0,
    "OP_UNIQUE_CARRIER": "AA",
    "OP_CARRIER_FL_NUM": 1234,
    "TAIL_NUM": "N123AA",
    "ORIGIN_AIRPORT_ID": 10135,
    "DEST_AIRPORT_ID": 10397,
}


class FakeModel:
    feature_names_in_ = np.array(list(FlightInput.model_fields))
    classes_ = np.array([0, 1])

    def predict(self, X):
        return np.full(len(X), 1)

    def predict_proba(self, X):
        return np.tile([0.2, 0.8], (len(X), 1))


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(
        api_module,
        "load_registered_model",
        lambda: (
            FakeModel(),
            {"name": "test-model", "alias": "champion", "version": "1"},
        ),
    )
    with TestClient(api_module.app) as test_client:
        yield test_client


def post(client, flight):
    return client.post("/classify", json={"flights": [flight]})


def test_valid_json_and_response_schema(client):
    response = post(client, FLIGHT)
    assert response.status_code == 200, response.text
    assert response.json() == {
        "predictions": [
            {
                "predicted_delay_class": 1,
                "probabilities": {"0": 0.2, "1": 0.8},
            }
        ]
    }
    assert client.get("/health").json()["status"] == "ok"
    assert set(client.get("/features").json()["required_features"]) == set(FLIGHT)


def test_multi_flight_batch(client):
    response = client.post("/classify", json={"flights": [FLIGHT, FLIGHT]})
    assert response.status_code == 200
    assert len(response.json()["predictions"]) == 2


@pytest.mark.parametrize(
    "change",
    [
        {"MONTH": 13},
        {"MONTH": True},
        {"YEAR": "2025"},
        {"DAY_OF_MONTH": 32},
        {"CRS_DEP_TIME": 1260},
        {"CRS_DEP_TIME": "1430"},
        {"DISTANCE": -50.0},
        {"DISTANCE": "600"},
        {"DISTANCE": None},
        {"OP_UNIQUE_CARRIER": ""},
        {"ORIGIN_AIRPORT_ID": 10135.0},
        {"ORIGIN_AIRPORT_ID": -2},
        {"DEP_DELAY": 20},  # future information must not enter the request
    ],
)
def test_invalid_flight_rejected_with_422(client, change):
    flight = {**FLIGHT, **change}
    response = post(client, flight)
    assert response.status_code == 422, response.text
    assert "detail" in response.json()


def test_missing_feature(client):
    flight = {k: v for k, v in FLIGHT.items() if k != "MONTH"}
    assert post(client, flight).status_code == 422


def test_invalid_calendar_date(client):
    flight = {**FLIGHT, "MONTH": 2, "DAY_OF_MONTH": 30}
    assert post(client, flight).status_code == 422


@pytest.mark.parametrize(
    "body",
    [{}, {"flights": []}, {"flights": [{}]}, {"flights": [None]}, [FLIGHT], FLIGHT],
)
def test_wrong_envelope(client, body):
    assert client.post("/classify", json=body).status_code == 422


def test_invalid_json_rejected(client):
    response = client.post(
        "/classify",
        content=b'{"flights": [',
        headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 422


def test_incorrect_content_type_rejected(client):
    response = client.post(
        "/classify", content="not-json", headers={"Content-Type": "text/plain"}
    )
    assert response.status_code == 422


def test_output_validation_rejects_invalid_probabilities(client, monkeypatch):
    def broken_predict(model, flights):
        return [{"predicted_delay_class": 1, "probabilities": {"0": 0.6, "1": 0.7}}]

    monkeypatch.setattr(api_module, "predict_flights", broken_predict)
    response = post(client, FLIGHT)
    assert response.status_code == 500
    assert response.json() == {"detail": "Inference failed"}


def test_output_validation_rejects_wrong_count(client, monkeypatch):
    monkeypatch.setattr(api_module, "predict_flights", lambda model, flights: [])
    response = post(client, FLIGHT)
    assert response.status_code == 500


def test_model_contract_detects_post_departure_features():
    class WrongModel:
        feature_names_in_ = [*FlightInput.model_fields, "DEP_DELAY"]

    with pytest.raises(RuntimeError, match="post-departure"):
        assert_model_contract(WrongModel())


def test_model_contract_detects_missing_feature():
    class WrongModel:
        feature_names_in_ = [f for f in FlightInput.model_fields if f != "DISTANCE"]

    with pytest.raises(RuntimeError, match="mismatch"):
        assert_model_contract(WrongModel())


def test_openapi_lists_classify(client):
    paths = client.get("/openapi.json").json()["paths"]
    assert "/classify" in paths
    assert "post" in paths["/classify"]
    assert "/predict" not in paths
