"""Scheduled input-drift job on the logged live traffic (Issue #72).

Takes the live predictions logged in a time window (default: the last 24 h),
rebuilds the API input features from the log and compares them with the training
reference of src/monitoring/drift.py. Sandbox traffic is excluded (mode='live').

Every run writes to --out:
- drift_report.json   latest report (per-feature PSI/KS/chi-square/unseen share)
- drift_history.csv   one row per feature and run, appended (drift over time)
- drift.prom          the same scores in Prometheus text format

`serve` repeats the run every --interval seconds and exposes the latest scores
on /metrics for Prometheus to scrape (no extra dependency); `run` is one shot,
for cron/systemd or a node_exporter textfile collector.

Thresholds (see drift.py): PSI > 0.1 warn, > 0.25 alert; unseen categories
> 5% warn, > 15% alert; windows under 500 flights are not scored.

CLI:
  python -m src.monitoring.drift_job run --db /app/logs/predictions.db --out reports/drift
  python -m src.monitoring.drift_job serve --db /app/logs/predictions.db --port 9108
"""

import argparse
import csv
import json
import logging
import sqlite3
import threading
from contextlib import closing
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pandas as pd

from src.inference.prediction_log import format_timestamp
from src.monitoring import drift

logger = logging.getLogger(__name__)

DEFAULT_WINDOW_HOURS = 24
DEFAULT_INTERVAL = 3600
DEFAULT_PORT = 9108
DEFAULT_OUT = drift.PROJECT_ROOT / "reports" / "drift"
STATUS_VALUE = {"insufficient_data": -1, "ok": 0, "warn": 1, "alert": 2}
OVERALL = "__overall__"
HISTORY_COLUMNS = [
    "run_at",
    "window_start",
    "window_end",
    "n",
    "feature",
    "type",
    "psi",
    "ks_statistic",
    "chi2_statistic",
    "unseen_share",
    "missing_share",
    "status",
]
# metric suffix -> (key in the per-feature report, help text)
FEATURE_METRICS = {
    "psi": ("psi", "Population stability index vs the training reference"),
    "ks_statistic": ("ks_statistic", "KS statistic vs the training sample (numeric)"),
    "unseen_share": ("unseen_share", "Share of values never seen in training"),
    "missing_share": ("missing_share", "Share of missing values in the window"),
}

_QUERY = """
SELECT fl_date, op_unique_carrier, op_carrier_fl_num, origin_airport_id,
       dest_airport_id, crs_dep_time, features_json
FROM predictions
WHERE mode = ? AND received_at >= ? AND received_at < ?
"""
_COLUMN_NAMES = {
    "fl_date": "FL_DATE",
    "op_unique_carrier": "OP_UNIQUE_CARRIER",
    "op_carrier_fl_num": "OP_CARRIER_FL_NUM",
    "origin_airport_id": "ORIGIN_AIRPORT_ID",
    "dest_airport_id": "DEST_AIRPORT_ID",
    "crs_dep_time": "CRS_DEP_TIME",
}
_NEEDED = [
    "FL_DATE",
    *drift.NUMERIC_FEATURES,
    *(c for c in drift.CATEGORICAL_FEATURES if c != "DAY_OF_WEEK"),
]


def load_window(
    db_path, start: datetime, end: datetime, mode: str = "live"
) -> pd.DataFrame:
    """API input features of the predictions logged in [start, end) for one mode."""
    # sqlite3's own context manager only ends the transaction; closing() closes it.
    with closing(sqlite3.connect(f"file:{Path(db_path)}?mode=ro", uri=True)) as conn:
        rows = pd.read_sql_query(
            _QUERY, conn, params=(mode, format_timestamp(start), format_timestamp(end))
        )
    # features_json holds exactly what the model received (DISTANCE, TAIL_NUM...);
    # the dedicated columns fill what a given model contract does not include.
    logged = pd.DataFrame([json.loads(s) for s in rows.pop("features_json")])
    data = logged.combine_first(rows.rename(columns=_COLUMN_NAMES))
    for col in _NEEDED:
        if col not in data:
            data[col] = pd.NA
    return data


def run_once(
    db_path,
    reference: dict,
    end: datetime,
    window_hours: float = DEFAULT_WINDOW_HOURS,
    mode: str = "live",
    out_dir=None,
) -> dict:
    """Score one window; writes the report, history and metrics when out_dir is set."""
    start = end - timedelta(hours=window_hours)
    report = drift.compare(reference, load_window(db_path, start, end, mode))
    report.update(
        mode=mode,
        window_start=format_timestamp(start),
        window_end=format_timestamp(end),
        run_at=format_timestamp(datetime.now(timezone.utc)),
    )
    if out_dir is not None:
        write_outputs(report, Path(out_dir))
    return report


def render_metrics(report: dict | None, last_run_ok: bool = True) -> str:
    """Prometheus text exposition of one report (thresholds included for dashboards)."""
    metrics: dict[str, tuple[str, list[tuple[dict, float]]]] = {}

    def add(name, help_text, labels, value):
        metrics.setdefault(f"flight_delay_drift_{name}", (help_text, []))[1].append(
            (labels, value)
        )

    add("last_run_success", "1 if the last drift run succeeded", {}, int(last_run_ok))
    for level, psi, unseen in (
        ("warn", drift.PSI_WARN, drift.UNSEEN_WARN),
        ("alert", drift.PSI_ALERT, drift.UNSEEN_ALERT),
    ):
        add("threshold", "Alert thresholds", {"metric": "psi", "level": level}, psi)
        add(
            "threshold",
            "Alert thresholds",
            {"metric": "unseen_share", "level": level},
            unseen,
        )
    if report is not None:
        add(
            "status",
            "0 ok, 1 warn, 2 alert, -1 window too small to score",
            {"feature": OVERALL},
            STATUS_VALUE[report["status"]],
        )
        add("window_flights", "Live flights in the window", {}, report["n"])
        for key in ("window_end", "run_at"):
            moment = datetime.fromisoformat(report[key])
            add(
                f"{key}_timestamp_seconds",
                f"Unix time of {key}",
                {},
                moment.timestamp(),
            )
        for feature, result in report["features"].items():
            add(
                "status",
                "0 ok, 1 warn, 2 alert, -1 window too small to score",
                {"feature": feature},
                STATUS_VALUE[result["status"]],
            )
            for suffix, (key, help_text) in FEATURE_METRICS.items():
                if result.get(key) is not None:
                    add(suffix, help_text, {"feature": feature}, result[key])

    lines = []
    for name, (help_text, samples) in metrics.items():
        lines += [f"# HELP {name} {help_text}", f"# TYPE {name} gauge"]
        for labels, value in samples:
            tags = ",".join(f'{k}="{v}"' for k, v in labels.items())
            lines.append(f"{name}{{{tags}}} {value}" if tags else f"{name} {value}")
    return "\n".join(lines) + "\n"


def _write_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def write_outputs(report: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_atomic(out_dir / "drift_report.json", json.dumps(report, indent=2))
    _write_atomic(out_dir / "drift.prom", render_metrics(report))

    history = out_dir / "drift_history.csv"
    is_new = not history.exists()
    context = {k: report[k] for k in ("run_at", "window_start", "window_end", "n")}
    rows = [{**context, "feature": OVERALL, "status": report["status"]}]
    rows += [
        {**context, "feature": feature, **result}
        for feature, result in report["features"].items()
    ]
    with history.open("a", newline="") as fh:
        writer = csv.DictWriter(fh, HISTORY_COLUMNS, extrasaction="ignore")
        if is_new:
            writer.writeheader()
        writer.writerows(rows)


class _MetricsHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.split("?")[0] != "/metrics":
            self.send_error(404)
            return
        body = self.server.metrics_text.encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


# Loopback only: Prometheus runs on the same host network (deploy/, #49 bandit B104).
def make_server(port: int, host: str = "127.0.0.1") -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), _MetricsHandler)
    server.metrics_text = render_metrics(None, last_run_ok=False)
    return server


def _scheduled_run(server, args, reference) -> None:
    try:
        report = run_once(
            args.db,
            reference,
            datetime.now(timezone.utc),
            args.window_hours,
            args.mode,
            args.out,
        )
        server.metrics_text = render_metrics(report)
        logger.info("Drift run: %s (n=%d)", report["status"], report["n"])
    except Exception:
        # Keep serving the last scores; last_run_success tells Prometheus it failed.
        logger.exception("Drift run failed")
        server.metrics_text = server.metrics_text.replace(
            "flight_delay_drift_last_run_success 1",
            "flight_delay_drift_last_run_success 0",
        )


def serve(args) -> None:
    reference = drift.load_reference(args.reference)
    server = make_server(args.port)
    stop = threading.Event()

    def loop():
        while True:
            _scheduled_run(server, args, reference)
            if stop.wait(args.interval):
                return

    threading.Thread(target=loop, name="drift-job", daemon=True).start()
    logger.info("Drift metrics on :%d/metrics every %ds", args.port, args.interval)
    try:
        server.serve_forever()
    finally:
        stop.set()


def _parse_end(value: str | None) -> datetime:
    if not value:
        return datetime.now(timezone.utc)
    moment = datetime.fromisoformat(value)
    return moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("run", "score one window and write the outputs"),
        ("serve", "score every --interval seconds and expose /metrics"),
    ):
        cmd = sub.add_parser(name, help=help_text)
        cmd.add_argument("--db", required=True, help="predictions.db (SQLite)")
        cmd.add_argument("--reference", default=drift.DEFAULT_REFERENCE)
        cmd.add_argument("--out", default=DEFAULT_OUT)
        cmd.add_argument("--window-hours", type=float, default=DEFAULT_WINDOW_HOURS)
        cmd.add_argument("--mode", default="live", help="traffic mode (live/sandbox)")
        if name == "run":
            cmd.add_argument("--end", help="window end, ISO UTC (default: now)")
        else:
            cmd.add_argument("--interval", type=int, default=DEFAULT_INTERVAL)
            cmd.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    if args.command == "serve":
        serve(args)
        return
    report = run_once(
        args.db,
        drift.load_reference(args.reference),
        _parse_end(args.end),
        args.window_hours,
        args.mode,
        args.out,
    )
    print(f"status: {report['status']} (n={report['n']}, mode={args.mode})")
    if report["features"]:
        print(drift.summary_table(report).to_string())


if __name__ == "__main__":
    main()
