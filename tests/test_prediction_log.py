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


ON_TIME_OUTCOME = {
    "DEP_TIME": 851, "DEP_DELAY": -5.0, "TAXI_OUT": 21.0, "WHEELS_OFF": 912,
    "WHEELS_ON": 1114, "TAXI_IN": 10.0, "ARR_TIME": 1124, "ARR_DELAY": -11.0,
    "ACTUAL_ELAPSED_TIME": 213.0, "AIR_TIME": 182.0, "CARRIER_DELAY": None,
    "WEATHER_DELAY": None, "NAS_DELAY": None, "SECURITY_DELAY": None,
    "LATE_AIRCRAFT_DELAY": None,
}  # fmt: skip
SEVERE_OUTCOME = {
    **ON_TIME_OUTCOME, "DEP_TIME": 1832, "DEP_DELAY": 97.0, "ARR_DELAY": 88.0,
    "CARRIER_DELAY": 0.0, "WEATHER_DELAY": 0.0, "NAS_DELAY": 6.0,
    "SECURITY_DELAY": 0.0, "LATE_AIRCRAFT_DELAY": 82.0,
}  # fmt: skip


def log_request(
    pl, request_id="req-1", flights=None, predictions=None, when=None, mode=None
):
    flights = flights if flights is not None else [FLIGHT]
    return pl.log(
        request_id=request_id,
        received_at=when or datetime.now(timezone.utc),
        model_info=MODEL_INFO,
        feature_names=FEATURES,
        flights=flights,
        predictions=predictions or ["on_time"] * len(flights),
        mode=mode,
    )


def log_labels(pl, request_id="req-1", labels=None, outcomes=None, mode="sandbox"):
    return pl.log_labels(
        request_id=request_id,
        mode=mode,
        received_at=datetime.now(timezone.utc),
        labels=labels or ["on_time", "severe_delay"],
        outcomes=outcomes or [ON_TIME_OUTCOME, SEVERE_OUTCOME],
    )


def read_rows(path, table="predictions"):
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in conn.execute(f"SELECT * FROM {table} ORDER BY id")]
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


def test_mode_is_stored(db_path):
    pl = PredictionLogger(db_path)
    pl.start()
    log_request(pl, "s", mode="sandbox")
    log_request(pl, "l", mode="live")
    log_request(pl, "unknown")
    pl.close()
    assert [r["mode"] for r in read_rows(db_path)] == ["sandbox", "live", None]


def test_database_from_before_mode_column_is_migrated(db_path):
    """The VM volume already holds a predictions table without `mode`."""
    db_path.parent.mkdir(parents=True)
    conn = sqlite3.connect(db_path)
    with conn:
        conn.execute(
            "CREATE TABLE predictions (id INTEGER PRIMARY KEY AUTOINCREMENT, "
            "request_id TEXT NOT NULL, instance_index INTEGER NOT NULL, "
            "received_at TEXT NOT NULL, model_name TEXT NOT NULL, model_alias TEXT, "
            "model_version TEXT NOT NULL, prediction TEXT NOT NULL, fl_date TEXT, "
            "op_unique_carrier TEXT, op_carrier_fl_num INTEGER, "
            "origin_airport_id INTEGER, dest_airport_id INTEGER, "
            "crs_dep_time INTEGER, features_json TEXT NOT NULL)"
        )
        conn.execute(
            "INSERT INTO predictions (request_id, instance_index, received_at, "
            "model_name, model_version, prediction, features_json) "
            "VALUES ('old', 0, ?, 'm', '1', 'on_time', '{}')",
            (format_timestamp(datetime.now(timezone.utc)),),
        )
    conn.close()

    pl = PredictionLogger(db_path)
    assert pl.start()
    log_request(pl, "new", mode="live")
    pl.close()

    rows = read_rows(db_path)
    assert [(r["request_id"], r["mode"]) for r in rows] == [
        ("old", None),
        ("new", "live"),
    ]
    conn = sqlite3.connect(db_path)
    try:
        indexes = {row[1] for row in conn.execute("PRAGMA index_list(predictions)")}
    finally:
        conn.close()
    assert "ix_predictions_mode_received_at" in indexes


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


# ---------- Labels (POST /labels) ----------


def test_labels_and_outcomes_are_stored(db_path):
    pl = PredictionLogger(db_path)
    pl.start()
    assert log_labels(pl, "6f1c0a4e-5d0b-4f0e-9a52-1c5b0f6f9a11") == (2, 0)
    pl.close()

    rows = read_rows(db_path, "labels")
    assert [r["instance_index"] for r in rows] == [0, 1]
    assert [r["label"] for r in rows] == ["on_time", "severe_delay"]
    assert {r["request_id"] for r in rows} == {"6f1c0a4e-5d0b-4f0e-9a52-1c5b0f6f9a11"}
    assert {r["mode"] for r in rows} == {"sandbox"}
    first, second = rows
    assert (first["dep_time"], first["arr_delay"], first["carrier_delay"]) == (
        851,
        -11.0,
        None,
    )
    assert (second["late_aircraft_delay"], second["nas_delay"]) == (82.0, 6.0)
    assert json.loads(second["outcome_json"]) == SEVERE_OUTCOME


def test_labels_are_idempotent(db_path):
    pl = PredictionLogger(db_path)
    pl.start()
    assert log_labels(pl, "r1") == (2, 0)
    assert log_labels(pl, "r1") == (0, 2)  # retried delivery
    assert log_labels(pl, "r2", labels=["on_time"], outcomes=[ON_TIME_OUTCOME]) == (
        1,
        0,
    )
    pl.close()

    # Also after a restart.
    pl = PredictionLogger(db_path)
    pl.start()
    assert log_labels(pl, "r1") == (0, 2)
    pl.close()
    assert [r["request_id"] for r in read_rows(db_path, "labels")] == ["r1", "r1", "r2"]


def test_odd_outcome_values_become_null_but_are_kept_raw(db_path):
    odd = {**ON_TIME_OUTCOME, "DEP_TIME": "0851", "ARR_DELAY": "n/a", "TAXI_IN": True}
    pl = PredictionLogger(db_path)
    pl.start()
    log_labels(pl, labels=["on_time"], outcomes=[odd])
    pl.close()

    row = read_rows(db_path, "labels")[0]
    assert (row["dep_time"], row["arr_delay"], row["taxi_in"]) == (851, None, None)
    assert json.loads(row["outcome_json"])["ARR_DELAY"] == "n/a"


def test_labels_join_with_predictions(db_path):
    pl = PredictionLogger(db_path)
    pl.start()
    log_request(pl, "req-9", [FLIGHT, FLIGHT], ["on_time", "on_time"], mode="sandbox")
    pl.close()  # flush the prediction queue
    pl = PredictionLogger(db_path)
    pl.start()
    log_labels(pl, "req-9")
    pl.close()

    conn = sqlite3.connect(db_path)
    try:
        joined = conn.execute(
            "SELECT p.instance_index, p.prediction, l.label FROM predictions p "
            "JOIN labels l USING (request_id, instance_index) "
            "WHERE p.mode = 'sandbox' ORDER BY p.instance_index"
        ).fetchall()
    finally:
        conn.close()
    assert joined == [(0, "on_time", "on_time"), (1, "on_time", "severe_delay")]


def test_labels_rejected_when_logger_not_running(db_path):
    with pytest.raises(RuntimeError):
        log_labels(PredictionLogger(db_path))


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


def test_retention_also_applies_to_labels(db_path):
    pl = PredictionLogger(db_path)
    pl.start()
    log_labels(pl, "recent")
    pl.close()
    conn = sqlite3.connect(db_path)
    with conn:
        conn.execute(
            "INSERT INTO labels (request_id, instance_index, received_at, label, "
            "outcome_json) VALUES ('old', 0, ?, 'on_time', '{}')",
            (format_timestamp(datetime.now(timezone.utc) - timedelta(days=31)),),
        )
    conn.close()

    pl = PredictionLogger(db_path, retention_days=30)
    pl.start()
    pl.close()
    assert {r["request_id"] for r in read_rows(db_path, "labels")} == {"recent"}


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
