"""Model monitoring exporter: drift, performance and subgroups on one /metrics.

Issues #75 and #77. Runs in its own container on the VM, next to the API, reading
the same prediction log (read-only connections). Three loops:

- drift (src/monitoring/drift_job.py) every --drift-interval seconds on the last
  --window-hours of live traffic; it also keeps writing the drift report and
  history to --out;
- performance (src/monitoring/performance_job.py) every --performance-interval
  seconds, for every mode in --modes;
- subgroup degradation (src/monitoring/subgroups.py, calibrated thresholds) every
  --subgroup-interval seconds on live traffic, writing its report and history to
  --subgroup-out.

The results are kept in memory and served together on /metrics, which
Prometheus scrapes (deploy/monitoring/prometheus/prometheus.yml). A failed run
keeps serving the previous values and sets its *_last_run_success to 0.

CLI:
  python -m src.monitoring.exporter --db /app/logs/predictions.db --host 127.0.0.1
"""

import argparse
import logging
import threading
from datetime import datetime, timezone
from http.server import ThreadingHTTPServer

from src.monitoring import drift, drift_job, performance, performance_job, subgroups

logger = logging.getLogger(__name__)

DEFAULT_PERFORMANCE_INTERVAL = 600
# Prefix of each job's metrics (for its *_last_run_success).
PREFIXES = {
    "drift": "flight_delay_drift",
    "performance": "flight_delay_perf",
    "subgroups": "flight_delay_subgroup",
}


class Exporter:
    """Latest metrics text of each job, combined for the /metrics handler."""

    def __init__(self):
        self._lock = threading.Lock()
        self._parts = {
            "drift": drift_job.render_metrics(None, last_run_ok=False),
            "performance": performance_job.failed_metrics(),
            "subgroups": subgroups.render_metrics(None, last_run_ok=False),
        }

    def update(self, name: str, text: str) -> None:
        with self._lock:
            self._parts[name] = text

    def mark_failed(self, name: str) -> None:
        metric = PREFIXES[name]
        with self._lock:
            self._parts[name] = self._parts[name].replace(
                f"{metric}_last_run_success 1", f"{metric}_last_run_success 0"
            )

    @property
    def metrics_text(self) -> str:
        with self._lock:
            return "".join(self._parts.values())


def run_drift(exporter: Exporter, args, reference: dict) -> None:
    try:
        report = drift_job.run_once(
            args.db,
            reference,
            datetime.now(timezone.utc),
            args.window_hours,
            "live",
            args.out,
        )
        exporter.update("drift", drift_job.render_metrics(report))
        logger.info("Drift run: %s (n=%d)", report["status"], report["n"])
    except Exception:
        logger.exception("Drift run failed")
        exporter.mark_failed("drift")


def run_performance(exporter: Exporter, args) -> None:
    try:
        text = performance_job.render_metrics(
            args.db, args.modes, args.window_hours, args.min_samples, args.days
        )
        exporter.update("performance", text)
        logger.info("Performance run: %d lines", len(text.splitlines()))
    except Exception:
        logger.exception("Performance run failed")
        exporter.mark_failed("performance")


def run_subgroups(exporter: Exporter, args, reference: dict | None) -> None:
    try:
        if reference is None:
            raise RuntimeError(f"no subgroup reference in {args.subgroup_reference}")
        report = subgroups.run_once(
            args.db, reference, args.window_hours, "live", args.subgroup_out
        )
        exporter.update("subgroups", subgroups.render_metrics(report))
        logger.info("Subgroup run: %s", report["status"])
    except Exception:
        logger.exception("Subgroup run failed")
        exporter.mark_failed("subgroups")


def _load_subgroup_reference(path) -> dict | None:
    """None (job reported as failing) instead of stopping drift and performance."""
    try:
        return subgroups.load_reference(path)
    except Exception:
        logger.exception("Subgroup reference not loaded: %s", path)
        return None


def _every(seconds: int, job, stop: threading.Event, name: str) -> threading.Thread:
    def loop():
        while True:
            job()
            if stop.wait(seconds):
                return

    thread = threading.Thread(target=loop, name=name, daemon=True)
    thread.start()
    return thread


class _Server(ThreadingHTTPServer):
    """The drift job's /metrics handler reads server.metrics_text per request."""

    exporter: Exporter

    @property
    def metrics_text(self) -> str:
        return self.exporter.metrics_text


def make_server(exporter: Exporter, port: int, host: str) -> ThreadingHTTPServer:
    server = _Server((host, port), drift_job._MetricsHandler)
    server.exporter = exporter
    return server


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--db", required=True, help="predictions.db (SQLite)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=drift_job.DEFAULT_PORT)
    parser.add_argument("--reference", default=drift.DEFAULT_REFERENCE)
    parser.add_argument("--out", default=None, help="drift report/history folder")
    parser.add_argument(
        "--window-hours", type=float, default=performance.DEFAULT_WINDOW_HOURS
    )
    parser.add_argument(
        "--modes",
        type=lambda s: s.split(","),
        default=list(performance_job.DEFAULT_MODES),
        help="comma-separated traffic modes for the performance metrics",
    )
    parser.add_argument(
        "--min-samples", type=int, default=performance.DEFAULT_MIN_SAMPLES
    )
    parser.add_argument("--days", type=int, default=performance_job.DEFAULT_DAYS)
    parser.add_argument(
        "--drift-interval", type=int, default=drift_job.DEFAULT_INTERVAL
    )
    parser.add_argument(
        "--performance-interval", type=int, default=DEFAULT_PERFORMANCE_INTERVAL
    )
    parser.add_argument("--subgroup-reference", default=subgroups.DEFAULT_REFERENCE)
    parser.add_argument("--subgroup-out", default=None, help="subgroup report folder")
    parser.add_argument(
        "--subgroup-interval", type=int, default=subgroups.DEFAULT_INTERVAL
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    reference = drift.load_reference(args.reference)
    exporter = Exporter()
    server = make_server(exporter, args.port, args.host)
    stop = threading.Event()
    _every(
        args.drift_interval, lambda: run_drift(exporter, args, reference), stop, "drift"
    )
    _every(
        args.performance_interval,
        lambda: run_performance(exporter, args),
        stop,
        "performance",
    )
    subgroup_reference = _load_subgroup_reference(args.subgroup_reference)
    _every(
        args.subgroup_interval,
        lambda: run_subgroups(exporter, args, subgroup_reference),
        stop,
        "subgroups",
    )
    logger.info("Monitoring metrics on %s:%d/metrics", args.host, args.port)
    try:
        server.serve_forever()
    finally:
        stop.set()
        server.server_close()


if __name__ == "__main__":
    main()
