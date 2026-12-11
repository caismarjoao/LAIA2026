"""HTTP contract tests (spec mlops_project_flight.v1.1). No Docker or MLflow needed."""

import json
import re
import sqlite3

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY

import src.inference.api as api_module
from src.data.calendar_features import derive_calendar_features
from src.data.load_data import load_config
from src.inference import lookup as lookup_module
from src.inference.contract import assert_model_contract
from src.inference.schemas import LEGACY_MODEL_FEATURES, MODEL_FEATURES

# A raw BTS record as the evaluator would send it: original column names,
# FL_DATE instead of our derived calendar columns, plus columns we do not use.
INSTANCE = {
    "FL_DATE": "2025-06-15",
    "OP_UNIQUE_CARRIER": "AA",
    "TAIL_NUM": "N123AA",
    "OP_CARRIER_FL_NUM": 1234,
    "ORIGIN_AIRPORT_ID": 10135,
    "ORIGIN": "ABE",
    "DEST_AIRPORT_ID": 10397,
    "DEST": "ATL",
    "CRS_DEP_TIME": 1430,
    "CRS_ARR_TIME": 1645,
    "CRS_ELAPSED_TIME": 135.0,
    "DISTANCE": 600.0,
}


class FakeModel:
    """Predicts the class from DISTANCE so the output order can be checked."""

    feature_names_in_ = np.array(MODEL_FEATURES)
    classes_ = np.array([0, 1, 2])

    def __init__(self):
        self.last_X = None

    def predict(self, X):
        self.last_X = X
        return np.array([int(d) % 3 if d == d else 0 for d in X["DISTANCE"]])


@pytest.fixture
def model():
    return FakeModel()


@pytest.fixture(autouse=True)
def no_prediction_log(monkeypatch):
    """Tests do not write a prediction log unless they ask for one."""
    monkeypatch.delenv("PREDICTION_LOG_PATH", raising=False)


@pytest.fixture
def client(monkeypatch, model):
    monkeypatch.setattr(
        api_module,
        "load_registered_model",
        lambda: (model, {"name": "test-model", "alias": "champion", "version": "1"}),
    )
    with TestClient(api_module.app) as test_client:
        yield test_client


@pytest.fixture
def log_path(monkeypatch, tmp_path):
    path = tmp_path / "logs" / "predictions.db"
    monkeypatch.setenv("PREDICTION_LOG_PATH", str(path))
    return path


def logged_rows(path, table="predictions"):
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in conn.execute(f"SELECT * FROM {table} ORDER BY id")]
    finally:
        conn.close()


@pytest.fixture
def logged_app(monkeypatch, model, log_path):
    """The app with the prediction log enabled.

    Use it as `with TestClient(logged_app) as c:`; leaving the block runs the
    shutdown, which flushes the queue before the database is read.
    """
    monkeypatch.setattr(
        api_module,
        "load_registered_model",
        lambda: (model, {"name": "test-model", "alias": "champion", "version": "1"}),
    )
    return api_module.app


def classify(client, *instances):
    return client.post("/classify", json={"instances": list(instances)})


# ---------- Valid requests ----------


def test_response_format_matches_spec(client):
    response = classify(client, INSTANCE)
    assert response.status_code == 200, response.text
    assert response.json() == {"classifications": ["on_time"]}  # 600 % 3 == 0
    assert client.get("/health").json()["status"] == "ok"


def test_batch_preserves_input_order(client):
    distances = [601, 600, 602, 602, 601, 600]  # -> classes 1, 0, 2, 2, 1, 0
    body = [{**INSTANCE, "DISTANCE": d} for d in distances]
    response = classify(client, *body)
    assert response.status_code == 200, response.text
    assert response.json()["classifications"] == [
        "moderate_delay",
        "on_time",
        "severe_delay",
        "severe_delay",
        "moderate_delay",
        "on_time",
    ]


def test_large_batch(client):
    response = classify(client, *[INSTANCE] * 5000)
    assert response.status_code == 200
    assert len(response.json()["classifications"]) == 5000


def test_empty_instances_returns_empty_list(client):
    response = classify(client)
    assert response.status_code == 200
    assert response.json() == {"classifications": []}


@pytest.mark.parametrize(
    "fl_date", ["2025-06-15", "6/15/2025 12:00:00 AM", "6/15/2025", " 2025-06-15 "]
)
def test_bts_date_formats_accepted(client, fl_date):
    assert classify(client, {**INSTANCE, "FL_DATE": fl_date}).status_code == 200


def test_calendar_features_derived_from_fl_date(client, model):
    assert classify(client, INSTANCE).status_code == 200
    row = model.last_X.iloc[0]
    assert row["FL_DATE"] == "2025-06-15"
    assert "YEAR" not in model.last_X.columns

    derived = derive_calendar_features(model.last_X).iloc[0]
    # 2025-06-15 is a Sunday -> DAY_OF_WEEK 7 (BTS convention, Monday=1)
    assert (derived["MONTH"], derived["DAY_OF_MONTH"], derived["DAY_OF_WEEK"]) == (
        6.0,
        15.0,
        7.0,
    )


def test_fl_date_overrides_inconsistent_calendar_columns(client, model):
    instance = {**INSTANCE, "MONTH": 1, "DAY_OF_WEEK": 3, "QUARTER": 1}
    assert classify(client, instance).status_code == 200
    row = model.last_X.iloc[0]
    assert row["FL_DATE"] == "2025-06-15"

    derived = derive_calendar_features(model.last_X).iloc[0]
    assert (derived["MONTH"], derived["DAY_OF_WEEK"]) == (6.0, 7.0)


def test_calendar_columns_without_fl_date(client, model):
    instance = {k: v for k, v in INSTANCE.items() if k != "FL_DATE"}
    instance.update({"YEAR": 2025, "MONTH": 6, "DAY_OF_MONTH": 15})
    assert classify(client, instance).status_code == 200
    assert model.last_X.iloc[0]["FL_DATE"] == "2025-06-15"

    derived = derive_calendar_features(model.last_X).iloc[0]
    assert derived["DAY_OF_WEEK"] == 7.0


def test_extra_and_post_departure_fields_are_ignored(client, model):
    instance = {**INSTANCE, "DEP_DELAY": 45, "ARR_DELAY": 60, "SOMETHING_NEW": "x"}
    assert classify(client, instance).status_code == 200
    assert "DEP_DELAY" not in model.last_X.columns
    assert "ARR_DELAY" not in model.last_X.columns


def test_unseen_categorical_values_accepted(client):
    instance = {
        **INSTANCE,
        "OP_UNIQUE_CARRIER": "ZZ9",
        "TAIL_NUM": "N0NEW",
        "ORIGIN_AIRPORT_ID": 99999,
    }
    assert classify(client, instance).status_code == 200


@pytest.mark.parametrize(
    "missing",
    ["TAIL_NUM", "DISTANCE", "OP_UNIQUE_CARRIER", "ORIGIN_AIRPORT_ID", "CRS_DEP_TIME"],
)
def test_missing_or_null_feature_is_imputed(client, model, missing):
    without = {k: v for k, v in INSTANCE.items() if k != missing}
    assert classify(client, without).status_code == 200
    assert classify(client, {**INSTANCE, missing: None}).status_code == 200


def test_blank_strings_treated_as_missing(client, model):
    assert classify(client, {**INSTANCE, "TAIL_NUM": ""}).status_code == 200
    assert model.last_X.iloc[0]["TAIL_NUM"] is None


def test_numeric_strings_are_coerced(client, model):
    instance = {**INSTANCE, "DISTANCE": "600", "CRS_DEP_TIME": "1430"}
    assert classify(client, instance).status_code == 200
    assert model.last_X.iloc[0]["CRS_DEP_TIME"] == 1430


def test_airport_ids_keep_integer_text_form(client, model):
    # Training encodes "10135"; a float column would produce "10135.0" (unseen).
    batch = [INSTANCE, {**INSTANCE, "ORIGIN_AIRPORT_ID": None}]
    assert classify(client, *batch).status_code == 200
    assert model.last_X["ORIGIN_AIRPORT_ID"].iloc[0] == 10135
    assert str(model.last_X["ORIGIN_AIRPORT_ID"].iloc[0]) == "10135"


# ---------- Invalid requests -> 422 with a meaningful message ----------


@pytest.mark.parametrize(
    "change",
    [
        {"FL_DATE": "2025-02-30"},
        {"FL_DATE": "not-a-date"},
        {"CRS_DEP_TIME": 1260},
        {"CRS_DEP_TIME": 2500},
        {"CRS_DEP_TIME": "abc"},
        {"DISTANCE": -50.0},
        {"DISTANCE": "far"},
        {"ORIGIN_AIRPORT_ID": -2},
        {"ORIGIN_AIRPORT_ID": 10135.5},
        {"OP_CARRIER_FL_NUM": 0},
    ],
)
def test_invalid_value_rejected_with_422(client, change):
    response = classify(client, INSTANCE, {**INSTANCE, **change})
    assert response.status_code == 422, response.text
    # The error points to the offending record (index 1) and field.
    locations = [error["loc"] for error in response.json()["detail"]]
    assert any(loc[:3] == ["body", "instances", 1] for loc in locations), locations


def test_no_date_information_rejected(client):
    instance = {k: v for k, v in INSTANCE.items() if k != "FL_DATE"}
    response = classify(client, instance)
    assert response.status_code == 422
    assert "FL_DATE" in response.text


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"flights": [INSTANCE]},
        {"instances": INSTANCE},
        {"instances": [None]},
        {"instances": ["text"]},
        [INSTANCE],
    ],
)
def test_wrong_envelope(client, body):
    assert client.post("/classify", json=body).status_code == 422


def test_invalid_json_rejected(client):
    response = client.post(
        "/classify",
        content=b'{"instances": [',
        headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 422


def test_too_many_instances_rejected(client):
    assert classify(client, *[INSTANCE] * 10_001).status_code == 422


# ---------- Server-side failures ----------


def test_unknown_model_class_returns_500(client, monkeypatch):
    monkeypatch.setattr(FakeModel, "predict", lambda self, X: np.full(len(X), 7))
    response = classify(client, INSTANCE)
    assert response.status_code == 500
    assert response.json() == {"detail": "Inference failed"}


def test_wrong_output_count_returns_500(client, monkeypatch):
    monkeypatch.setattr(api_module, "predict_flights", lambda model, flights: [])
    assert classify(client, INSTANCE).status_code == 500


# ---------- Model/API contract checked at startup ----------


def test_model_contract_detects_post_departure_features():
    class WrongModel(FakeModel):
        feature_names_in_ = [*MODEL_FEATURES, "DEP_DELAY"]

    with pytest.raises(RuntimeError, match="post-departure"):
        assert_model_contract(WrongModel())


def test_model_contract_detects_missing_feature():
    class WrongModel(FakeModel):
        feature_names_in_ = [f for f in MODEL_FEATURES if f != "DISTANCE"]

    with pytest.raises(RuntimeError, match="mismatch"):
        assert_model_contract(WrongModel())


def test_legacy_champion_still_served(monkeypatch):
    """A champion trained before #51 must keep working after the API is redeployed."""

    class LegacyModel(FakeModel):
        feature_names_in_ = np.array(LEGACY_MODEL_FEATURES)

    legacy = LegacyModel()
    monkeypatch.setattr(
        api_module,
        "load_registered_model",
        lambda: (legacy, {"name": "test-model", "alias": "champion", "version": "1"}),
    )
    with TestClient(api_module.app) as legacy_client:
        response = classify(legacy_client, INSTANCE)

    assert response.status_code == 200, response.text
    assert list(legacy.last_X.columns) == LEGACY_MODEL_FEATURES
    row = legacy.last_X.iloc[0]
    assert (row["YEAR"], row["QUARTER"], row["DAY_OF_WEEK"]) == (2025, 2, 7)


def test_model_contract_detects_unknown_class():
    class WrongModel(FakeModel):
        classes_ = np.array([0, 1, 2, 3])

    with pytest.raises(RuntimeError, match="category name"):
        assert_model_contract(WrongModel())


# ---------- Request id and persistent prediction log ----------


def test_request_id_generated_when_missing(client):
    response = classify(client, INSTANCE)
    assert re.fullmatch(r"[0-9a-f]{32}", response.headers["X-Request-ID"])
    other = classify(client, INSTANCE).headers["X-Request-ID"]
    assert other != response.headers["X-Request-ID"]


def test_client_request_id_is_echoed(client):
    response = client.post(
        "/classify", json={"instances": [INSTANCE]}, headers={"X-Request-ID": "abc-1"}
    )
    assert response.headers["X-Request-ID"] == "abc-1"
    # The body still follows the spec exactly.
    assert response.json() == {"classifications": ["on_time"]}


def test_unsafe_client_request_id_is_replaced(client):
    response = client.post(
        "/classify",
        json={"instances": [INSTANCE]},
        headers={"X-Request-ID": "x" * 65},
    )
    assert re.fullmatch(r"[0-9a-f]{32}", response.headers["X-Request-ID"])


def test_predictions_are_logged(monkeypatch, model, log_path):
    monkeypatch.setattr(
        api_module,
        "load_registered_model",
        lambda: (model, {"name": "test-model", "alias": "champion", "version": "1"}),
    )
    distances = [601, 600, 602]  # -> moderate_delay, on_time, severe_delay
    body = {"instances": [{**INSTANCE, "DISTANCE": d} for d in distances]}
    with TestClient(api_module.app) as logged_client:
        response = logged_client.post(
            "/classify", json=body, headers={"X-Request-ID": "round-1-req-7"}
        )
    # Leaving the TestClient runs the shutdown, which flushes the queue.
    assert response.status_code == 200, response.text

    rows = logged_rows(log_path)
    assert [r["instance_index"] for r in rows] == [0, 1, 2]
    assert [r["prediction"] for r in rows] == response.json()["classifications"]
    assert {r["request_id"] for r in rows} == {"round-1-req-7"}
    assert {(r["model_name"], r["model_version"]) for r in rows} == {
        ("test-model", "1")
    }
    assert re.fullmatch(
        r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}\+00:00", rows[0]["received_at"]
    )
    assert (rows[0]["fl_date"], rows[0]["op_unique_carrier"]) == ("2025-06-15", "AA")
    assert rows[0]["op_carrier_fl_num"] == 1234
    features = json.loads(rows[0]["features_json"])
    assert list(features) == MODEL_FEATURES
    assert "DEP_DELAY" not in features and "ORIGIN" not in features


def test_rejected_and_empty_requests_are_not_logged(monkeypatch, model, log_path):
    monkeypatch.setattr(
        api_module,
        "load_registered_model",
        lambda: (model, {"name": "test-model", "alias": "champion", "version": "1"}),
    )
    with TestClient(api_module.app) as logged_client:
        assert classify(logged_client, {**INSTANCE, "DISTANCE": -1}).status_code == 422
        assert classify(logged_client).status_code == 200
    assert logged_rows(log_path) == []


def test_prediction_log_failure_does_not_break_classify(client, monkeypatch):
    class BrokenLogger:
        def log(self, **kwargs):
            raise RuntimeError("disk on fire")

    monkeypatch.setattr(client.app.state, "prediction_logger", BrokenLogger())
    response = classify(client, INSTANCE)
    assert response.status_code == 200
    assert response.json() == {"classifications": ["on_time"]}


def test_openapi_lists_classify(client):
    paths = client.get("/openapi.json").json()["paths"]
    assert "post" in paths["/classify"]
    assert "post" in paths["/labels"]


# ---------- request_id and mode sent by the leaderboard in the body ----------

LEADERBOARD_ID = "6f1c0a4e-5d0b-4f0e-9a52-1c5b0f6f9a11"


def test_body_request_id_and_mode_are_logged(logged_app, log_path):
    body = {"request_id": LEADERBOARD_ID, "mode": "sandbox", "instances": [INSTANCE]}
    with TestClient(logged_app) as c:
        response = c.post("/classify", json=body, headers={"X-Request-ID": "header-id"})
    assert response.status_code == 200, response.text
    # The body still follows the spec; the header returns the id that was used.
    assert response.json() == {"classifications": ["on_time"]}
    assert response.headers["X-Request-ID"] == LEADERBOARD_ID
    rows = logged_rows(log_path)
    assert [(r["request_id"], r["mode"]) for r in rows] == [(LEADERBOARD_ID, "sandbox")]


@pytest.mark.parametrize(
    "extra",
    [
        {"request_id": None, "mode": None},
        {"request_id": "x" * 65, "mode": "x" * 100},
        {"request_id": {"nested": 1}, "mode": 3},
    ],
)
def test_unusable_request_id_or_mode_never_reject_classify(client, extra):
    response = client.post("/classify", json={"instances": [INSTANCE], **extra})
    assert response.status_code == 200, response.text
    assert re.fullmatch(r"[0-9a-f]{32}", response.headers["X-Request-ID"])


# ---------- POST /labels ----------


def labels_body(request_id=LEADERBOARD_ID, mode="sandbox", **changes):
    body = {
        "request_id": request_id,
        "mode": mode,
        "labels": ["on_time", "severe_delay"],
        "outcomes": [
            {"DEP_TIME": 851, "DEP_DELAY": -5.0, "ARR_TIME": 1124, "ARR_DELAY": -11.0,
             "CARRIER_DELAY": None, "LATE_AIRCRAFT_DELAY": None},
            {"DEP_TIME": 1832, "DEP_DELAY": 97.0, "ARR_DELAY": 88.0,
             "CARRIER_DELAY": 0.0, "NAS_DELAY": 6.0, "LATE_AIRCRAFT_DELAY": 82.0},
        ],
    }  # fmt: skip
    return {**body, **changes}


def test_labels_are_stored_and_join_with_predictions(logged_app, log_path):
    classify_body = {
        "request_id": LEADERBOARD_ID,
        "mode": "sandbox",
        "instances": [{**INSTANCE, "DISTANCE": d} for d in (600, 602)],
    }
    with TestClient(logged_app) as c:
        assert c.post("/classify", json=classify_body).status_code == 200
        response = c.post("/labels", json=labels_body())
    assert response.status_code == 200
    assert response.json() == {"status": "received"}

    labels = logged_rows(log_path, "labels")
    assert [(r["instance_index"], r["label"]) for r in labels] == [
        (0, "on_time"),
        (1, "severe_delay"),
    ]
    assert {(r["request_id"], r["mode"]) for r in labels} == {
        (LEADERBOARD_ID, "sandbox")
    }
    assert (labels[1]["arr_delay"], labels[1]["late_aircraft_delay"]) == (88.0, 82.0)
    assert labels[0]["carrier_delay"] is None

    conn = sqlite3.connect(log_path)
    try:
        joined = conn.execute(
            "SELECT p.prediction, l.label FROM predictions p "
            "JOIN labels l USING (request_id, instance_index) ORDER BY p.instance_index"
        ).fetchall()
    finally:
        conn.close()
    assert joined == [("on_time", "on_time"), ("severe_delay", "severe_delay")]


def test_repeated_delivery_is_not_duplicated(logged_app, log_path):
    with TestClient(logged_app) as c:
        for _ in range(3):
            assert c.post("/labels", json=labels_body()).status_code == 200
    assert len(logged_rows(log_path, "labels")) == 2


@pytest.mark.parametrize(
    "body",
    [
        labels_body(labels=["on_time"]),  # one label for two outcomes
        labels_body(labels=["late", "on_time"]),  # unknown category
        labels_body(request_id="x" * 65),
        {k: v for k, v in labels_body().items() if k != "request_id"},
        labels_body(outcomes="not a list"),
        [1, 2, 3],
    ],
)
def test_invalid_delivery_is_logged_and_answered_200(
    logged_app, log_path, caplog, body
):
    with caplog.at_level("WARNING", logger=api_module.logger.name):
        with TestClient(logged_app) as c:
            response = c.post("/labels", json=body)
    assert response.status_code == 200
    assert response.json() == {"status": "rejected"}
    assert "Invalid /labels delivery" in caplog.text
    assert logged_rows(log_path, "labels") == []


def test_malformed_json_delivery_is_answered_200(client, caplog):
    with caplog.at_level("WARNING", logger=api_module.logger.name):
        response = client.post(
            "/labels",
            content=b'{"request_id": ',
            headers={"Content-Type": "application/json"},
        )
    assert response.status_code == 200
    assert "invalid JSON" in caplog.text


def test_labels_answered_200_when_log_disabled(client):
    # The `client` fixture runs without PREDICTION_LOG_PATH.
    response = client.post("/labels", json=labels_body())
    assert response.status_code == 200
    assert response.json() == {"status": "received"}


def test_storage_failure_asks_for_retry(client, monkeypatch):
    class BrokenLogger:
        def log_labels(self, **kwargs):
            raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(client.app.state, "prediction_logger", BrokenLogger())
    response = client.post("/labels", json=labels_body())
    assert response.status_code == 503


# ---------- Prometheus metrics (GET /metrics) ----------
# The registry is global and shared by all tests, so every check compares the
# value before and after the request.


def metric(sample, /, **labels):
    return REGISTRY.get_sample_value(sample, labels) or 0.0


def test_metrics_endpoint_exposes_prometheus_text(client):
    response = client.get("/metrics")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    for name in (
        "http_requests_total",
        "http_request_duration_seconds",
        "classify_batch_size",
        "predictions_total",
        "model_info",
    ):
        assert f"# TYPE {name}" in response.text
    assert "/metrics" not in client.get("/openapi.json").json()["paths"]


def test_model_version_is_exposed(client):
    assert metric("model_info", name="test-model", alias="champion", version="1") == 1


def test_classify_counts_requests_latency_batch_and_classes(client):
    before = {
        "requests": metric(
            "http_requests_total", endpoint="/classify", method="POST", status="200"
        ),
        "latency": metric("http_request_duration_seconds_count", endpoint="/classify"),
        "batches": metric("classify_batch_size_count"),
        "flights": metric("classify_batch_size_sum"),
        "on_time": metric("predictions_total", category="on_time", mode="live"),
        "severe": metric("predictions_total", category="severe_delay", mode="live"),
    }
    body = {
        "mode": "live",
        "instances": [{**INSTANCE, "DISTANCE": d} for d in (600, 603, 602)],
    }  # -> on_time, on_time, severe_delay
    assert client.post("/classify", json=body).status_code == 200

    assert (
        metric("http_requests_total", endpoint="/classify", method="POST", status="200")
        == before["requests"] + 1
    )
    assert (
        metric("http_request_duration_seconds_count", endpoint="/classify")
        == before["latency"] + 1
    )
    assert metric("classify_batch_size_count") == before["batches"] + 1
    assert metric("classify_batch_size_sum") == before["flights"] + 3
    assert (
        metric("predictions_total", category="on_time", mode="live")
        == before["on_time"] + 2
    )
    assert (
        metric("predictions_total", category="severe_delay", mode="live")
        == before["severe"] + 1
    )


def test_unknown_mode_is_grouped(client):
    before = metric("predictions_total", category="on_time", mode="unknown")
    classify(client, INSTANCE)  # no mode in the body
    assert metric("predictions_total", category="on_time", mode="unknown") == before + 1


def test_classify_errors_are_counted_by_type(client, monkeypatch):
    validation = metric("classify_errors_total", type="validation")
    inference = metric("classify_errors_total", type="inference")
    unprocessable = metric(
        "http_requests_total", endpoint="/classify", method="POST", status="422"
    )

    assert classify(client, {**INSTANCE, "DISTANCE": -1}).status_code == 422
    monkeypatch.setattr(FakeModel, "predict", lambda self, X: np.full(len(X), 7))
    assert classify(client, INSTANCE).status_code == 500

    assert metric("classify_errors_total", type="validation") == validation + 1
    assert metric("classify_errors_total", type="inference") == inference + 1
    assert (
        metric("http_requests_total", endpoint="/classify", method="POST", status="422")
        == unprocessable + 1
    )


def test_unknown_paths_and_scrapes_do_not_create_series(client):
    unmatched = metric(
        "http_requests_total", endpoint="unmatched", method="GET", status="404"
    )
    assert client.get("/no/such/path/123").status_code == 404
    client.get("/metrics")
    assert (
        metric("http_requests_total", endpoint="unmatched", method="GET", status="404")
        == unmatched + 1
    )
    assert 'endpoint="/no/such/path/123"' not in client.get("/metrics").text
    assert 'endpoint="/metrics"' not in client.get("/metrics").text


def test_label_deliveries_are_counted_once(logged_app):
    def deliveries(status):
        return metric("labels_deliveries_total", status=status, mode="sandbox")

    received, duplicate = deliveries("received"), deliveries("duplicate")
    severe = metric("labels_received_total", category="severe_delay", mode="sandbox")
    rejected = metric("labels_deliveries_total", status="rejected", mode="unknown")

    with TestClient(logged_app) as c:
        body = labels_body(request_id="metrics-test-1")
        assert c.post("/labels", json=body).status_code == 200
        assert c.post("/labels", json=body).status_code == 200  # retried delivery
        assert c.post("/labels", json={"bad": 1}).status_code == 200

    assert deliveries("received") == received + 1
    assert deliveries("duplicate") == duplicate + 1
    assert (
        metric("labels_received_total", category="severe_delay", mode="sandbox")
        == severe + 1
    )
    assert (
        metric("labels_deliveries_total", status="rejected", mode="unknown")
        == rejected + 1
    )


def test_failed_label_storage_is_counted(client, monkeypatch):
    class BrokenLogger:
        def log_labels(self, **kwargs):
            raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(client.app.state, "prediction_logger", BrokenLogger())
    before = metric("labels_deliveries_total", status="failed", mode="sandbox")
    assert client.post("/labels", json=labels_body()).status_code == 503
    assert (
        metric("labels_deliveries_total", status="failed", mode="sandbox") == before + 1
    )


# ---------- Features from other flights: lookup store (#67) ----------

LOOKUP_FEATURES = lookup_module.LOOKUP_FEATURES


class LookupModel(FakeModel):
    """A model trained with the features from other flights (#54, #55)."""

    feature_names_in_ = np.array([*MODEL_FEATURES, *LOOKUP_FEATURES])


def raw_flight(tail, origin, dest, dep, arr, arr_delay, number):
    """One BTS row of 2024-03-01 (times HHMM) as in the download."""
    return {
        "FL_DATE": "2024-03-01",
        "OP_UNIQUE_CARRIER": "AA",
        "OP_CARRIER_FL_NUM": number,
        "TAIL_NUM": tail,
        "ORIGIN_AIRPORT_ID": origin,
        "DEST_AIRPORT_ID": dest,
        "CRS_DEP_TIME": dep,
        "CRS_ARR_TIME": arr,
        "CRS_ELAPSED_TIME": (arr // 100 * 60 + arr % 100)
        - (dep // 100 * 60 + dep % 100),
        "ARR_DELAY": arr_delay,
        "DEP_DELAY": arr_delay,
        "TAXI_OUT": 15.0,
        "ARR_DELAY_NEW": max(arr_delay, 0.0),
        "DISTANCE": 500.0,
        "CANCELLED": 0,
        "DIVERTED": 0,
    }


# The flight being predicted: N1 from 10002 at 13:00, so the cutoff is 12:00.
LOOKUP_INSTANCE = {
    **INSTANCE,
    "FL_DATE": "2024-03-01",
    "TAIL_NUM": "N1",
    "OP_CARRIER_FL_NUM": 300,
    "ORIGIN_AIRPORT_ID": 10002,
    "DEST_AIRPORT_ID": 10003,
    "CRS_DEP_TIME": 1300,
}


@pytest.fixture
def lookup_store(tmp_path, monkeypatch):
    """A real store, built like on the VM, with the production config."""
    rows = [
        # N1's previous leg: lands at 10002 at 11:10 (10:30 + 40 min), before the
        # cutoff and inside the 2 h arrivals window.
        raw_flight("N1", 10001, 10002, 900, 1030, 40.0, 100),
        # Lands at 10002 after the cutoff (12:30 + 5 h): must not be used.
        raw_flight("N2", 10001, 10002, 1100, 1230, 300.0, 200),
        # The predicted flight itself is in the download (#89): never its outcome.
        raw_flight("N1", 10002, 10003, 1300, 1430, 500.0, 300),
    ]
    raw = tmp_path / "raw" / "2024"
    raw.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(raw / "2024_03.csv", index=False)
    config = dict(load_config(lookup_module.DEFAULT_CONFIG))
    lookup_module.build_store(tmp_path / "raw", tmp_path / "store", config)
    # Training means: the API must NOT use them (the pipeline imputes medians).
    (tmp_path / "store" / "fallback.json").write_text('{"ORIGIN_DEP_DELAY_MEAN": 7.0}')
    monkeypatch.setenv("LOOKUP_STORE_PATH", str(tmp_path / "store"))
    monkeypatch.delenv("LOOKUP_HISTORY", raising=False)
    return tmp_path / "store"


def serve(monkeypatch, model):
    monkeypatch.setattr(
        api_module,
        "load_registered_model",
        lambda: (model, {"name": "test-model", "alias": "champion", "version": "2"}),
    )
    return TestClient(api_module.app)


def test_contract_accepts_lookup_features_and_returns_them():
    class SomeLookup(FakeModel):
        feature_names_in_ = [*MODEL_FEATURES, "PREV_ARR_DELAY", "PREV_LEG_STATUS"]

    class LegacyLookup(FakeModel):
        feature_names_in_ = [*LEGACY_MODEL_FEATURES, "ORIGIN_ARR_COUNT"]

    assert assert_model_contract(FakeModel()) == []
    assert assert_model_contract(SomeLookup()) == ["PREV_ARR_DELAY", "PREV_LEG_STATUS"]
    assert assert_model_contract(LegacyLookup()) == ["ORIGIN_ARR_COUNT"]


def test_contract_still_rejects_unknown_features_next_to_lookup_ones():
    class WrongModel(FakeModel):
        feature_names_in_ = [*MODEL_FEATURES, "PREV_ARR_DELAY", "CRS_ARR_TIME"]

    with pytest.raises(RuntimeError, match="mismatch"):
        assert_model_contract(WrongModel())


def test_model_with_lookup_features_does_not_start_without_the_store(monkeypatch):
    monkeypatch.delenv("LOOKUP_STORE_PATH", raising=False)
    with pytest.raises(RuntimeError, match="no lookup store"):
        with serve(monkeypatch, LookupModel()):
            pass


def test_model_with_lookup_features_needs_every_one_in_the_store(
    monkeypatch, lookup_store
):
    class Partial:
        feature_names = ["PREV_ARR_DELAY"]

    monkeypatch.setattr(api_module.FlightLookup, "from_env", lambda: Partial())
    with pytest.raises(RuntimeError, match="does not compute"):
        with serve(monkeypatch, LookupModel()):
            pass


def test_lookup_features_come_from_the_store_not_from_the_request(
    monkeypatch, lookup_store, log_path
):
    model = LookupModel()
    # A client cannot inject a value: the request schema drops these fields.
    sent = {**LOOKUP_INSTANCE, "PREV_ARR_DELAY": 999.0, "ORIGIN_ARR_COUNT": 99}
    before = metric("lookup_duration_seconds_count")
    with serve(monkeypatch, model) as lookup_client:
        response = classify(lookup_client, sent)
        health = lookup_client.get("/health").json()

    assert response.status_code == 200, response.text
    X = model.last_X
    assert list(X.columns) == [*MODEL_FEATURES, *LOOKUP_FEATURES]
    row = X.iloc[0]
    assert row["PREV_LEG_STATUS"] == 1  # the previous leg has arrived
    assert row["PREV_ARR_DELAY"] == 40.0  # not 999 (request) nor 500 (own outcome)
    assert row["ORIGIN_ARR_COUNT"] == 1  # N2 lands after the cutoff
    assert row["ORIGIN_ARR_DELAY_MEAN"] == 40.0
    # No data in the window: NaN as in training, not the fallback mean (7.0).
    assert row["ORIGIN_DEP_COUNT"] == 0 and np.isnan(row["ORIGIN_DEP_DELAY_MEAN"])
    # Same dtypes as the processed training Parquet.
    assert X["PREV_LEG_STATUS"].dtype == "int8"
    assert X["ORIGIN_ARR_COUNT"].dtype == "int32"
    assert X["PREV_ARR_DELAY"].dtype == "float64"

    assert health["lookup"]["history"] == "same_day"
    assert health["lookup"]["first_date"] == "2024-03-01"
    assert metric("lookup_duration_seconds_count") == before + 1

    features_text = logged_rows(log_path)[0]["features_json"]
    assert "NaN" not in features_text  # valid JSON: missing values are null
    features = json.loads(features_text)
    assert features["PREV_ARR_DELAY"] == 40.0 and features["PREV_LEG_STATUS"] == 1
    assert features["ORIGIN_DEP_DELAY_MEAN"] is None


def test_model_without_lookup_features_does_not_open_the_store(
    monkeypatch, model, lookup_store
):
    with serve(monkeypatch, model) as base_client:
        assert classify(base_client, LOOKUP_INSTANCE).status_code == 200
        assert base_client.get("/health").json()["lookup"] is None
    assert list(model.last_X.columns) == MODEL_FEATURES
