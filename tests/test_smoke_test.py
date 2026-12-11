"""Post-deploy smoke test (deploy/smoke_test.py, Issue #76)."""

import importlib.util
import json
import socket
import subprocess  # nosec B404
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY

import src.inference.api as api_module
from src.inference.schemas import MODEL_FEATURES
from src.monitoring.performance import load_predictions

SCRIPT = Path(__file__).resolve().parents[1] / "deploy" / "smoke_test.py"
_spec = importlib.util.spec_from_file_location("smoke_test", SCRIPT)
smoke = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(smoke)

HEALTH = {"status": "ok", "model": {"name": "m", "alias": "champion", "version": "3"}}
N = len(smoke.INSTANCES)


class RealisticModel:
    """Fails on a missing column, as the real pipeline would."""

    feature_names_in_ = np.array(MODEL_FEATURES)
    classes_ = np.array([0, 1, 2])

    def predict(self, X):
        assert list(X.columns) == MODEL_FEATURES
        return np.arange(len(X)) % 3


@pytest.fixture
def app(monkeypatch, tmp_path):
    db = tmp_path / "predictions.db"
    monkeypatch.setenv("PREDICTION_LOG_PATH", str(db))
    monkeypatch.setattr(
        api_module,
        "load_registered_model",
        lambda: (RealisticModel(), {"name": "m", "alias": "champion", "version": "3"}),
    )
    return api_module.app, db


# ---------- Against the real API ----------


def test_smoke_requests_pass_against_the_real_api(app):
    application, _ = app
    with TestClient(application) as client:
        health = client.get("/health")
        assert smoke.check_health(health.status_code, health.json()) == []
        response = client.post("/classify", json=smoke.request_body("smoke-abc"))
        assert smoke.check_classify(response.status_code, response.json(), N) == []


def test_smoke_traffic_stays_out_of_live_monitoring(app):
    application, db = app
    before = REGISTRY.get_sample_value(
        "predictions_total", {"category": "on_time", "mode": "smoke"}
    )
    with TestClient(application) as client:  # leaving flushes the log
        client.post("/classify", json=smoke.request_body("smoke-abc"))

    assert len(load_predictions(db, "smoke")) == N
    assert load_predictions(db, "live").empty
    assert load_predictions(db, "sandbox").empty
    after = REGISTRY.get_sample_value(
        "predictions_total", {"category": "on_time", "mode": "smoke"}
    )
    assert after == (before or 0) + 1  # predictions 0, 1, 2 -> one on_time


# ---------- Response checks ----------


@pytest.mark.parametrize(
    "status, body",
    [
        (503, {"detail": "starting"}),
        (200, {"status": "degraded", "model": HEALTH["model"]}),
        (200, {"status": "ok"}),
        (200, {"status": "ok", "model": {"name": "m", "version": ""}}),
        (200, None),
    ],
)
def test_bad_health_is_reported(status, body):
    assert smoke.check_health(status, body)


@pytest.mark.parametrize(
    "status, body",
    [
        (500, {"detail": "Inference failed"}),
        (422, {"detail": []}),
        (200, None),
        (200, ["on_time"] * N),
        (200, {"predictions": ["on_time"] * N}),
        (200, {"classifications": ["on_time"] * N, "extra": 1}),
        (200, {"classifications": ["on_time"] * (N - 1)}),
        (200, {"classifications": ["on_time"] * (N - 1) + ["late"]}),
        (200, {"classifications": "on_time"}),
    ],
)
def test_bad_classify_is_reported(status, body):
    assert smoke.check_classify(status, body, N)


# ---------- The script over HTTP ----------


def serve(health, classify):
    """A local HTTP server answering with fixed (status, body) pairs."""
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def _answer(self, status, body):
            raw = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            self._answer(*health)

        def do_POST(self):
            length = int(self.headers["Content-Length"])
            seen.append(json.loads(self.rfile.read(length)))
            self._answer(*classify)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_port}", seen


@pytest.fixture
def http():
    servers = []

    def start(health=(200, HEALTH), classify=(200, None)):
        server, url, seen = serve(health, classify)
        servers.append(server)
        return url, seen

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


def test_main_passes_and_sends_smoke_mode(http, capsys):
    url, seen = http(classify=(200, {"classifications": ["on_time"] * N}))
    assert smoke.main(["--url", url + "/", "--request-id", "smoke-1"]) == 0
    assert seen == [smoke.request_body("smoke-1")]
    assert seen[0]["mode"] == "smoke"
    assert "OK - smoke test passed" in capsys.readouterr().out


@pytest.mark.parametrize(
    "health, classify",
    [
        ((503, {"detail": "x"}), (200, {"classifications": ["on_time"] * N})),
        ((200, HEALTH), (500, {"detail": "Inference failed"})),
        ((200, HEALTH), (200, b"<html>not json</html>")),
        ((200, HEALTH), (200, {"classifications": []})),
    ],
)
def test_main_fails_the_deployment(http, capsys, health, classify):
    url, _ = http(health, classify)
    assert smoke.main(["--url", url]) == 1
    assert "SMOKE TEST FAILED" in capsys.readouterr().err


def test_main_fails_when_api_is_unreachable(capsys):
    with socket.socket() as sock:  # a free port with nothing listening
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    assert smoke.main(["--url", f"http://127.0.0.1:{port}", "--timeout", "2"]) == 1
    assert "cannot reach" in capsys.readouterr().err


@pytest.mark.parametrize("answer, code", [(["on_time"] * N, 0), (["on_time"], 1)])
def test_script_from_stdin_as_deploy_vm_runs_it(http, answer, code):
    """docker exec -i <container> python - --request-id ... < deploy/smoke_test.py"""
    url, seen = http(classify=(200, {"classifications": answer}))
    with SCRIPT.open("rb") as stdin:
        result = subprocess.run(  # nosec B603
            [sys.executable, "-", "--url", url, "--request-id", "smoke-0123456789ab"],
            stdin=stdin,
            capture_output=True,
            timeout=60,
        )
    assert result.returncode == code, result.stderr
    assert seen[0]["request_id"] == "smoke-0123456789ab"


def test_health_failure_skips_classify(http):
    url, seen = http(health=(503, {"detail": "x"}))
    assert smoke.main(["--url", url]) == 1
    assert seen == []
