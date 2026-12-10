"""Persistent log of /classify predictions, for monitoring with delayed labels.

Every classified flight becomes one row in a SQLite database, so it can be
joined later with the ground truth released after each round (join key:
FL_DATE, OP_UNIQUE_CARRIER, OP_CARRIER_FL_NUM, ORIGIN_AIRPORT_ID).

Design:
- The endpoint only puts one item per request on a bounded in-memory queue
  (put_nowait, no I/O). A single background thread owns the SQLite connection,
  builds the rows and writes them in batches.
- Logging must never break or slow down inference: when the queue is full or a
  write fails, the records are dropped, counted and reported in the log.
- Retention: rows older than retention_days are deleted at startup and then
  once per cleanup_interval. 0 keeps everything.
"""

import json
import logging
import os
import queue
import sqlite3
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

logger = logging.getLogger(__name__)

DEFAULT_RETENTION_DAYS = 180

_SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    request_id        TEXT    NOT NULL,
    instance_index    INTEGER NOT NULL,
    received_at       TEXT    NOT NULL,
    model_name        TEXT    NOT NULL,
    model_alias       TEXT,
    model_version     TEXT    NOT NULL,
    prediction        TEXT    NOT NULL,
    fl_date           TEXT,
    op_unique_carrier TEXT,
    op_carrier_fl_num INTEGER,
    origin_airport_id INTEGER,
    dest_airport_id   INTEGER,
    crs_dep_time      INTEGER,
    features_json     TEXT    NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_predictions_received_at
    ON predictions (received_at);
CREATE INDEX IF NOT EXISTS ix_predictions_request_id
    ON predictions (request_id);
CREATE INDEX IF NOT EXISTS ix_predictions_join_key
    ON predictions (fl_date, op_unique_carrier, op_carrier_fl_num, origin_airport_id);
"""

_INSERT = """
INSERT INTO predictions (
    request_id, instance_index, received_at, model_name, model_alias,
    model_version, prediction, fl_date, op_unique_carrier, op_carrier_fl_num,
    origin_airport_id, dest_airport_id, crs_dep_time, features_json
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
"""

_STOP = object()


def format_timestamp(moment: datetime) -> str:
    """UTC ISO-8601 with a fixed width, so text order equals time order."""
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc).isoformat(timespec="milliseconds")


class PredictionLogger:
    def __init__(
        self,
        path: str | Path,
        retention_days: int = DEFAULT_RETENTION_DAYS,
        max_queue: int = 1000,
        batch_size: int = 200,
        flush_interval: float = 1.0,
        cleanup_interval: float = 24 * 3600,
    ):
        self.path = Path(path)
        self.retention_days = retention_days
        self.batch_size = batch_size
        self.flush_interval = flush_interval
        self.cleanup_interval = cleanup_interval
        self.dropped = 0  # predictions lost because of a full queue or a failed write
        self._queue: queue.Queue = queue.Queue(maxsize=max_queue)
        self._thread: threading.Thread | None = None
        self._accepting = False

    @classmethod
    def from_env(cls) -> "PredictionLogger | None":
        """Logging is enabled only when PREDICTION_LOG_PATH is set."""
        path = os.getenv("PREDICTION_LOG_PATH", "").strip()
        if not path:
            return None
        retention = int(
            os.getenv("PREDICTION_LOG_RETENTION_DAYS", str(DEFAULT_RETENTION_DAYS))
        )
        return cls(path, retention_days=retention)

    # ---------- lifecycle ----------

    def start(self) -> bool:
        """Create the schema, apply retention and start the writer thread.

        Returns False (and leaves logging disabled) if the database cannot be
        opened, so a storage problem never stops the API from serving.
        """
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            conn = self._connect()
            try:
                # auto_vacuum only takes effect on a new, empty database.
                conn.execute("PRAGMA auto_vacuum = INCREMENTAL")
                conn.execute("PRAGMA journal_mode = WAL")
                conn.executescript(_SCHEMA)
                self._purge_expired(conn)
            finally:
                conn.close()
        except (OSError, sqlite3.Error):
            logger.exception("Prediction log disabled: cannot open %s", self.path)
            return False

        self._accepting = True
        self._thread = threading.Thread(
            target=self._run, name="prediction-log-writer", daemon=True
        )
        self._thread.start()
        logger.info(
            "Prediction log enabled at %s (retention: %s days)",
            self.path,
            self.retention_days or "unlimited",
        )
        return True

    def close(self, timeout: float = 10.0) -> None:
        """Stop accepting records and write everything still queued."""
        if self._thread is None:
            return
        self._accepting = False
        self._queue.put(_STOP)  # blocking: the stop marker must not be lost
        self._thread.join(timeout)
        if self._thread.is_alive():
            logger.error("Prediction log writer did not stop within %ss", timeout)
        self._thread = None
        if self.dropped:
            logger.warning("Prediction log dropped %d predictions", self.dropped)

    # ---------- called by the endpoint ----------

    def log(
        self,
        *,
        request_id: str,
        received_at: datetime,
        model_info: dict,
        feature_names: list[str],
        flights: list[dict],
        predictions: list[str],
    ) -> bool:
        """Queue one request. Never blocks and never raises on a full queue."""
        if not flights:
            return True
        if not self._accepting:
            return False
        item = (
            request_id,
            format_timestamp(received_at),
            dict(model_info),
            list(feature_names),
            flights,
            list(predictions),
        )
        try:
            self._queue.put_nowait(item)
        except queue.Full:
            self.dropped += len(flights)
            logger.warning(
                "Prediction log queue full: dropped request %s (%d predictions)",
                request_id,
                len(flights),
            )
            return False
        return True

    # ---------- writer thread ----------

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=30)
        conn.execute("PRAGMA busy_timeout = 30000")
        conn.execute("PRAGMA synchronous = NORMAL")
        return conn

    def _run(self) -> None:
        try:
            conn = self._connect()
        except sqlite3.Error:
            logger.exception("Prediction log writer cannot open %s", self.path)
            self._accepting = False
            self._drain_after_failure()
            return

        next_cleanup = time.monotonic() + self.cleanup_interval
        try:
            stop = False
            while not stop:
                batch, stop = self._next_batch()
                if batch:
                    self._write(conn, batch)
                if self.retention_days and time.monotonic() >= next_cleanup:
                    try:
                        self._purge_expired(conn)
                    except sqlite3.Error:
                        logger.exception("Prediction log retention cleanup failed")
                    next_cleanup = time.monotonic() + self.cleanup_interval
        finally:
            conn.close()

    def _next_batch(self) -> tuple[list, bool]:
        """Wait up to flush_interval for one item, then take what is queued."""
        batch: list = []
        try:
            first = self._queue.get(timeout=self.flush_interval)
        except queue.Empty:
            return batch, False
        if first is _STOP:
            return batch, True
        batch.append(first)
        while len(batch) < self.batch_size:
            try:
                item = self._queue.get_nowait()
            except queue.Empty:
                break
            if item is _STOP:
                return batch, True
            batch.append(item)
        return batch, False

    def _write(self, conn: sqlite3.Connection, batch: list) -> None:
        expected = sum(len(item[4]) for item in batch)
        try:
            rows = [row for item in batch for row in _rows_for_request(*item)]
            with conn:  # one transaction per batch
                conn.executemany(_INSERT, rows)
        except Exception:
            # Any failure only loses this batch: the writer thread must survive.
            self.dropped += expected
            logger.exception("Prediction log write failed: %d rows dropped", expected)

    def _drain_after_failure(self) -> None:
        while True:
            item = self._queue.get()
            if item is _STOP:
                return
            self.dropped += len(item[4])

    def _purge_expired(self, conn: sqlite3.Connection) -> int:
        if not self.retention_days:
            return 0
        cutoff = format_timestamp(
            datetime.now(timezone.utc) - timedelta(days=self.retention_days)
        )
        with conn:
            deleted = conn.execute(
                "DELETE FROM predictions WHERE received_at < ?", (cutoff,)
            ).rowcount
        if deleted:
            conn.execute("PRAGMA incremental_vacuum")
            logger.info("Prediction log retention: deleted %d rows", deleted)
        return deleted


def _rows_for_request(
    request_id, received_at, model_info, feature_names, flights, predictions
):
    for index, (flight, prediction) in enumerate(zip(flights, predictions)):
        yield (
            request_id,
            index,
            received_at,
            str(model_info.get("name", "")),
            model_info.get("alias"),
            str(model_info.get("version", "")),
            prediction,
            _as_text(flight.get("FL_DATE")),
            flight.get("OP_UNIQUE_CARRIER"),
            flight.get("OP_CARRIER_FL_NUM"),
            flight.get("ORIGIN_AIRPORT_ID"),
            flight.get("DEST_AIRPORT_ID"),
            flight.get("CRS_DEP_TIME"),
            # Exactly the columns the model received (its feature_names_in_).
            json.dumps(
                {name: flight.get(name) for name in feature_names},
                default=str,
                separators=(",", ":"),
            ),
        )


def _as_text(value):
    return None if value is None else str(value)
