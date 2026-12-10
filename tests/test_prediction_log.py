"""Persistent prediction log (src/inference/prediction_log.py). No Docker needed."""

import json
import sqlite3
import threading
import time
from datetime import datetime, timedelta, timezone

import pytest

from src.inference import prediction_log as prediction_log_module
from src.inference.prediction_log import PredictionLogger, format_timestamp

MODEL_INFO = {"name": "test-model", "alias": "champion", "version": "7"}
FEATURES = ["FL_DATE", "CRS_DEP_TIME", "DISTANCE", "OP_UNIQUE_CARRIER"]
FLIGHT = {
    "FL_DATE": "2025-06-15",
    "CRS_DEP_TIME": 1430,
    "DISTANCE": 600.0,
    "OP_UNIQUE_CARRIER": "AA",
    "OP_CARRIER_FL_NUM": 1234,
    "ORIGIN_AIRPORT_ID": 10135,
    "DEST_AIRPORT_ID": 10397,
    "TAIL_NUM": "N123AA",
}


def log_request(pl, request_id="req-1", flights=None, predictions=None, when=None):
    flights = flights if flights is not None else [FLIGHT]
    return pl.log(
        request_id=request_id,
        received_at=when or datetime.now(timezone.utc),
        model_info=MODEL_INFO,
        feature_names=FEATURES,
        flights=flights,
        predictions=predictions or ["on_time"] * len(flights),
    )


def read_rows(path):
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in conn.execute("SELECT * FROM predictions ORDER BY id")]
    finally:
        conn.close()


@pytest.fixture
def db_path(tmp_path):
    return tmp_path / "logs" / "predictions.db"


def test_rows_are_written_and_flushed_on_close(db_path):
    pl = PredictionLogger(db_path)
    assert pl.start()
    flights = [FLIGHT, {**FLIGHT, "DISTANCE": 900.0, "TAIL_NUM": None}]
    assert log_request(pl, "abc", flights, ["on_time", "severe_delay"])
    pl.close()

    rows = read_rows(db_path)
    assert [r["instance_index"] for r in rows] == [0, 1]
    assert [r["prediction"] for r in rows] == ["on_time", "severe_delay"]
    first = rows[0]
    assert first["request_id"] == "abc"
    assert (first["model_name"], first["model_alias"], first["model_version"]) == (
        "test-model",
        "champion",
        "7",
    )
    assert (first["fl_date"], first["op_unique_carrier"]) == ("2025-06-15", "AA")
    assert (first["op_carrier_fl_num"], first["origin_airport_id"]) == (1234, 10135)
    assert (first["dest_airport_id"], first["crs_dep_time"]) == (10397, 1430)
    # Only the model's own features are stored, in its order.
    assert list(json.loads(first["features_json"])) == FEATURES
    assert json.loads(rows[1]["features_json"])["DISTANCE"] == 900.0


def test_timestamp_is_utc_iso8601(db_path):
    pl = PredictionLogger(db_path)
    pl.start()
    when = datetime(2026, 12, 10, 14, 30, 5, 123000, tzinfo=timezone.utc)
    log_request(pl, when=when)
    pl.close()
    assert read_rows(db_path)[0]["received_at"] == "2026-12-10T14:30:05.123+00:00"


def test_naive_and_offset_timestamps_are_normalised_to_utc():
    lisbon_summer = timezone(timedelta(hours=1))
    aware = datetime(2026, 7, 1, 13, 0, tzinfo=lisbon_summer)
    assert format_timestamp(aware) == "2026-07-01T12:00:00.000+00:00"
    assert format_timestamp(datetime(2026, 7, 1, 12)) == "2026-07-01T12:00:00.000+00:00"


def test_database_uses_wal(db_path):
    pl = PredictionLogger(db_path)
    pl.start()
    pl.close()
    conn = sqlite3.connect(db_path)
    try:
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    finally:
        conn.close()


def test_data_survives_a_restart(db_path):
    for request_id in ("first", "second"):
        pl = PredictionLogger(db_path)
        pl.start()
        log_request(pl, request_id)
        pl.close()
    assert [r["request_id"] for r in read_rows(db_path)] == ["first", "second"]


def test_empty_request_writes_nothing(db_path):
    pl = PredictionLogger(db_path)
    pl.start()
    assert log_request(pl, flights=[], predictions=[])
    pl.close()
    assert read_rows(db_path) == []


def test_from_env_disabled_without_path(monkeypatch):
    monkeypatch.delenv("PREDICTION_LOG_PATH", raising=False)
    assert PredictionLogger.from_env() is None


def test_from_env_reads_path_and_retention(monkeypatch, db_path):
    monkeypatch.setenv("PREDICTION_LOG_PATH", str(db_path))
    monkeypatch.setenv("PREDICTION_LOG_RETENTION_DAYS", "30")
    pl = PredictionLogger.from_env()
    assert (pl.path, pl.retention_days) == (db_path, 30)


def test_unwritable_location_disables_logging(tmp_path):
    blocker = tmp_path / "not-a-folder"
    blocker.write_text("x")
    pl = PredictionLogger(blocker / "predictions.db")
    assert pl.start() is False
    assert log_request(pl) is False
    pl.close()  # no-op, must not raise


def test_log_before_start_is_rejected(db_path):
    assert log_request(PredictionLogger(db_path)) is False


# ---------- Non-blocking behaviour ----------


def test_full_queue_drops_without_blocking(db_path, monkeypatch):
    release = threading.Event()
    real_write = PredictionLogger._write

    def slow_write(self, conn, batch):
        release.wait(timeout=10)
        real_write(self, conn, batch)

    monkeypatch.setattr(PredictionLogger, "_write", slow_write)
    pl = PredictionLogger(db_path, max_queue=2, batch_size=1)
    pl.start()

    started = time.perf_counter()
    results = [log_request(pl, f"r{i}") for i in range(10)]
    elapsed = time.perf_counter() - started

    assert elapsed < 0.5  # the endpoint never waits for the disk
    assert not all(results)
    assert pl.dropped == results.count(False)

    release.set()
    pl.close()
    assert len(read_rows(db_path)) == results.count(True)


def test_write_failure_is_counted_and_logging_continues(db_path, monkeypatch):
    calls = {"n": 0}
    real_rows = prediction_log_module._rows_for_request

    def flaky_rows(*item):
        calls["n"] += 1
        if calls["n"] == 1:
            raise ValueError("boom")
        return real_rows(*item)

    monkeypatch.setattr(prediction_log_module, "_rows_for_request", flaky_rows)
    pl = PredictionLogger(db_path, batch_size=1)
    pl.start()
    log_request(pl, "bad")
    log_request(pl, "good")
    pl.close()

    assert [r["request_id"] for r in read_rows(db_path)] == ["good"]
    assert pl.dropped == 1


# ---------- Retention ----------


def insert_row(path, request_id, received_at):
    conn = sqlite3.connect(path)
    with conn:
        conn.execute(
            "INSERT INTO predictions (request_id, instance_index, received_at, "
            "model_name, model_version, prediction, features_json) "
            "VALUES (?, 0, ?, 'm', '1', 'on_time', '{}')",
            (request_id, format_timestamp(received_at)),
        )
    conn.close()


def test_retention_deletes_only_expired_rows(db_path):
    pl = PredictionLogger(db_path)
    pl.start()
    pl.close()
    now = datetime.now(timezone.utc)
    insert_row(db_path, "old", now - timedelta(days=31))
    insert_row(db_path, "recent", now - timedelta(days=29))

    pl = PredictionLogger(db_path, retention_days=30)
    pl.start()  # retention runs at startup
    pl.close()
    assert [r["request_id"] for r in read_rows(db_path)] == ["recent"]


def test_retention_zero_keeps_everything(db_path):
    pl = PredictionLogger(db_path)
    pl.start()
    pl.close()
    insert_row(db_path, "ancient", datetime.now(timezone.utc) - timedelta(days=3650))

    pl = PredictionLogger(db_path, retention_days=0)
    pl.start()
    pl.close()
    assert [r["request_id"] for r in read_rows(db_path)] == ["ancient"]


def test_periodic_cleanup_runs_in_writer(db_path):
    pl = PredictionLogger(db_path)
    pl.start()
    pl.close()

    pl = PredictionLogger(
        db_path, retention_days=30, flush_interval=0.05, cleanup_interval=0.1
    )
    pl.start()
    insert_row(db_path, "old", datetime.now(timezone.utc) - timedelta(days=60))
    deadline = time.monotonic() + 5
    while read_rows(db_path) and time.monotonic() < deadline:
        time.sleep(0.05)
    pl.close()
    assert read_rows(db_path) == []
