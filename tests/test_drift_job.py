"""Scheduled drift job on the prediction log (src/monitoring/drift_job.py)."""

import csv
import json
import threading
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone

import pytest

from src.inference.prediction_log import PredictionLogger
from src.monitoring import drift, drift_job
from tests.test_drift import make_flights

END = datetime(2026, 12, 10, 12, 0, tzinfo=timezone.utc)
FEATURES = [
    "FL_DATE",
    "CRS_DEP_TIME",
    "DISTANCE",
    "OP_UNIQUE_CARRIER",
    "TAIL_NUM",
    "ORIGIN_AIRPORT_ID",
    "DEST_AIRPORT_ID",
    "OP_CARRIER_FL_NUM",
]
MODEL_INFO = {"name": "test-model", "alias": "champion", "version": "1"}


@pytest.fixture(scope="module")
def reference():
    return drift.build_reference(make_flights(20_000, seed=0))


def log_flights(db, flights, when, mode="live"):
    """Write flights to a real prediction log (same schema the API uses)."""
    logger = PredictionLogger(db, retention_days=0)
    assert logger.start()
    records = flights.to_dict("records")
    logger.log(
        request_id=f"req-{when.isoformat()}-{mode}",
        received_at=when,
        model_info=MODEL_INFO,
        feature_names=FEATURES,
        flights=records,
        predictions=["on_time"] * len(records),
        mode=mode,
    )
    logger.close()


def test_load_window_keeps_live_traffic_inside_the_window(tmp_path):
    db = tmp_path / "predictions.db"
    inside = END - timedelta(hours=1)
    log_flights(db, make_flights(30, seed=1), inside)
    log_flights(db, make_flights(20, seed=2), inside, mode="sandbox")
    log_flights(db, make_flights(10, seed=3), END - timedelta(hours=30))

    window = drift_job.load_window(db, END - timedelta(hours=24), END)

    assert len(window) == 30
    assert {"CRS_DEP_TIME", "DISTANCE", "TAIL_NUM", "FL_DATE"} <= set(window)
    assert (
        len(drift_job.load_window(db, END - timedelta(hours=24), END, "sandbox")) == 20
    )


def test_stable_window_is_ok_and_writes_outputs(tmp_path, reference):
    db, out = tmp_path / "predictions.db", tmp_path / "out"
    log_flights(db, make_flights(3_000, seed=1), END - timedelta(hours=2))

    report = drift_job.run_once(db, reference, END, out_dir=out)

    assert report["status"] == "ok" and report["n"] == 3_000
    saved = json.loads((out / "drift_report.json").read_text())
    assert saved["window_end"] == "2026-12-10T12:00:00.000+00:00"
    metrics = (out / "drift.prom").read_text()
    assert 'flight_delay_drift_status{feature="__overall__"} 0' in metrics
    assert 'flight_delay_drift_threshold{metric="psi",level="alert"} 0.25' in metrics


def test_shifted_live_traffic_alerts_in_metrics_and_history(tmp_path, reference):
    db, out = tmp_path / "predictions.db", tmp_path / "out"
    log_flights(
        db, make_flights(3_000, seed=1, dep_shift=500), END - timedelta(hours=2)
    )

    drift_job.run_once(db, reference, END, out_dir=out)
    drift_job.run_once(db, reference, END, out_dir=out)  # a second scheduled run

    metrics = (out / "drift.prom").read_text()
    assert 'flight_delay_drift_status{feature="CRS_DEP_TIME"} 2' in metrics
    assert 'flight_delay_drift_status{feature="__overall__"} 2' in metrics
    with (out / "drift_history.csv").open() as fh:
        rows = list(csv.DictReader(fh))
    dep = [r for r in rows if r["feature"] == "CRS_DEP_TIME"]
    assert len(dep) == 2 and all(r["status"] == "alert" for r in dep)


def test_sandbox_traffic_does_not_count(tmp_path, reference):
    db = tmp_path / "predictions.db"
    log_flights(db, make_flights(3_000, seed=1, dep_shift=500), END, mode="sandbox")
    log_flights(db, make_flights(100, seed=1), END - timedelta(hours=1))

    report = drift_job.run_once(db, reference, END + timedelta(hours=1))

    assert report["n"] == 100 and report["status"] == "insufficient_data"
    metrics = drift_job.render_metrics(report)
    assert 'flight_delay_drift_status{feature="__overall__"} -1' in metrics
    assert "flight_delay_drift_psi" not in metrics


def test_empty_window_is_insufficient_data(tmp_path, reference):
    db = tmp_path / "predictions.db"
    log_flights(db, make_flights(10, seed=1), END - timedelta(days=3))

    report = drift_job.run_once(db, reference, END)

    assert report["n"] == 0 and report["status"] == "insufficient_data"


def test_metrics_endpoint_serves_the_latest_scores(reference):
    server = drift_job.make_server(0, host="127.0.0.1")
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        with urllib.request.urlopen(f"{url}/metrics", timeout=5) as response:
            body = response.read().decode()
        assert "flight_delay_drift_last_run_success 0" in body  # nothing scored yet
        with pytest.raises(urllib.error.HTTPError) as err:
            urllib.request.urlopen(f"{url}/other", timeout=5)
        err.value.close()
        assert err.value.code == 404
    finally:
        server.shutdown()
        server.server_close()


def test_cli_run(tmp_path, reference, capsys):
    db, out, ref = tmp_path / "predictions.db", tmp_path / "out", tmp_path / "ref.json"
    drift.save_reference(reference, ref)
    log_flights(db, make_flights(2_000, seed=1), END - timedelta(hours=3))

    drift_job.main(
        ["run", "--db", str(db), "--reference", str(ref), "--out", str(out)]
        + ["--end", END.isoformat()]
    )

    assert "status: ok (n=2000" in capsys.readouterr().out
    assert (out / "drift.prom").exists()
