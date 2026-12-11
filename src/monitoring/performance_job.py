"""Live model performance as Prometheus metrics, for the Grafana dashboards (Issue #75).

Runs src/monitoring/performance.py on the prediction log and renders the result
in Prometheus text format (prefix flight_delay_perf_), one series per traffic
mode (live and sandbox):

- macro-F1, accuracy and the always-on_time baseline, for the latest 24 h window
  (one daily round) and for all time, plus per-class F1/recall and the true
  vs predicted class counts of the labelled flights;
- one series per day with labels (a leaderboard round), for the per-round table;
- per airline, per origin airport and per model version on the latest window
  (groups under --min-samples labelled flights are left out, so a handful of
  flights does not show up as a degraded subgroup).

Prometheus scrapes the values every run, so the window metrics also become a
time series (macro-F1 over time, per-airline heatmaps). Served together with the
drift scores by src/monitoring/exporter.py; `run` writes performance.prom once.

CLI:
  python -m src.monitoring.performance_job run --db /app/logs/predictions.db --out reports/
"""

import argparse
import math
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.monitoring import performance

PREFIX = "flight_delay_perf_"
DEFAULT_MODES = ("live", "sandbox")
DEFAULT_DAYS = 60
GROUP_LABELS = {
    "by_carrier": "carrier",
    "by_origin": "origin",
    "by_model_version": "model_version",
}
HELP = {
    "last_run_success": "1 if the last performance run succeeded",
    "run_at_timestamp_seconds": "Unix time of the last performance run",
    "predictions": "Logged predictions",
    "labelled_flights": "Predictions with a label delivered on /labels",
    "label_coverage": "Share of the predictions with a label",
    "macro_f1": "Macro-F1 on the labelled flights (leaderboard metric)",
    "accuracy": "Accuracy on the labelled flights",
    "baseline_macro_f1": "Macro-F1 of always predicting on_time on the same flights",
    "class_f1": "F1 per delay category",
    "class_recall": "Recall per delay category",
    "class_true": "Labelled flights per true delay category",
    "class_predicted": "Labelled flights per predicted delay category",
    "window_end_timestamp_seconds": "Unix time of the latest labelled prediction",
    "daily_macro_f1": "Macro-F1 per day of predictions (one leaderboard round)",
    "daily_accuracy": "Accuracy per day of predictions",
    "daily_baseline_macro_f1": "Always-on_time macro-F1 per day of predictions",
    "daily_labelled_flights": "Labelled flights per day of predictions",
    "group_macro_f1": "Macro-F1 per subgroup on the latest window",
    "group_baseline_macro_f1": "Always-on_time macro-F1 per subgroup on the latest window",
    "group_labelled_flights": "Labelled flights per subgroup on the latest window",
}


class Metrics:
    """Collects gauge samples and renders them in Prometheus text format."""

    def __init__(self):
        self.samples: dict[str, list[tuple[dict, float]]] = {}

    def add(self, name: str, labels: dict, value) -> None:
        if value is None or (isinstance(value, float) and not math.isfinite(value)):
            return
        self.samples.setdefault(name, []).append((labels, float(value)))

    def render(self) -> str:
        lines = []
        for name, samples in self.samples.items():
            full = PREFIX + name
            lines += [f"# HELP {full} {HELP[name]}", f"# TYPE {full} gauge"]
            for labels, value in samples:
                tags = ",".join(f'{k}="{_escape(v)}"' for k, v in labels.items())
                text = repr(value)  # full precision (timestamps)
                lines.append(f"{full}{{{tags}}} {text}" if tags else f"{full} {text}")
        return "\n".join(lines) + "\n"


def _escape(value) -> str:
    return str(value).replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")


def _group_key(value) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "unknown"
    # Airport ids come back as floats when a group column has NULLs.
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return str(value)


def add_summary(metrics: Metrics, labels: dict, summary: dict, df: pd.DataFrame):
    metrics.add("predictions", labels, summary["n_predictions"])
    metrics.add("labelled_flights", labels, summary["n_labelled"])
    metrics.add("label_coverage", labels, summary["label_coverage"])
    if not summary["n_labelled"]:
        return
    for key in ("macro_f1", "accuracy", "baseline_macro_f1"):
        metrics.add(key, labels, summary[key])
    labelled = df[df["label"].notna()]
    predicted = labelled["prediction"].value_counts()
    for category in performance.LABELS:
        tags = {**labels, "category": category}
        metrics.add("class_f1", tags, summary[f"f1_{category}"])
        metrics.add("class_recall", tags, summary[f"recall_{category}"])
        metrics.add("class_true", tags, summary[f"support_{category}"])
        metrics.add("class_predicted", tags, int(predicted.get(category, 0)))


def collect_mode(
    metrics: Metrics,
    df: pd.DataFrame,
    mode: str,
    window_hours: float = performance.DEFAULT_WINDOW_HOURS,
    min_samples: int = performance.DEFAULT_MIN_SAMPLES,
    days: int = DEFAULT_DAYS,
) -> None:
    """Add every performance series of one traffic mode."""
    recent = performance.window(df, window_hours)
    for scope, data in (("window", recent), ("all_time", df)):
        add_summary(
            metrics, {"mode": mode, "scope": scope}, performance.summarize(data), data
        )
    if len(recent):
        latest = recent.loc[recent["label"].notna(), "received_at"].max()
        metrics.add("window_end_timestamp_seconds", {"mode": mode}, latest.timestamp())

    daily = performance.over_time(df[df["label"].notna()], "D")
    for row in daily.tail(days).to_dict("records"):
        tags = {"mode": mode, "day": row["period"][:10]}
        metrics.add("daily_macro_f1", tags, row["macro_f1"])
        metrics.add("daily_accuracy", tags, row["accuracy"])
        metrics.add("daily_baseline_macro_f1", tags, row["baseline_macro_f1"])
        metrics.add("daily_labelled_flights", tags, row["n_labelled"])

    for name, column in performance.GROUPS.items():
        samples = 1 if column == "model_version" else min_samples
        table = performance.by_group(recent, column, samples)
        for row in table.to_dict("records"):
            tags = {
                "mode": mode,
                "group": GROUP_LABELS[name],
                "key": _group_key(row[column]),
            }
            metrics.add("group_macro_f1", tags, row["macro_f1"])
            metrics.add("group_baseline_macro_f1", tags, row.get("baseline_macro_f1"))
            metrics.add("group_labelled_flights", tags, row["n"])


def render_metrics(
    db_path,
    modes=DEFAULT_MODES,
    window_hours: float = performance.DEFAULT_WINDOW_HOURS,
    min_samples: int = performance.DEFAULT_MIN_SAMPLES,
    days: int = DEFAULT_DAYS,
) -> str:
    """Prometheus text with the performance of every mode in the prediction log."""
    metrics = Metrics()
    metrics.add("last_run_success", {}, 1)
    metrics.add("run_at_timestamp_seconds", {}, datetime.now(timezone.utc).timestamp())
    for mode in modes:
        df = performance.load_predictions(db_path, mode)
        collect_mode(metrics, df, mode, window_hours, min_samples, days)
    return metrics.render()


def failed_metrics() -> str:
    metrics = Metrics()
    metrics.add("last_run_success", {}, 0)
    return metrics.render()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    cmd = sub.add_parser("run", help="compute once and write performance.prom")
    cmd.add_argument("--db", required=True, help="predictions.db (SQLite)")
    cmd.add_argument("--out", required=True, help="output directory")
    cmd.add_argument("--modes", default=",".join(DEFAULT_MODES))
    cmd.add_argument(
        "--window-hours", type=float, default=performance.DEFAULT_WINDOW_HOURS
    )
    cmd.add_argument("--min-samples", type=int, default=performance.DEFAULT_MIN_SAMPLES)
    cmd.add_argument("--days", type=int, default=DEFAULT_DAYS)
    args = parser.parse_args(argv)

    text = render_metrics(
        args.db, args.modes.split(","), args.window_hours, args.min_samples, args.days
    )
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "performance.prom").write_text(text)
    print(f"{len(text.splitlines())} linhas em {out / 'performance.prom'}")


if __name__ == "__main__":
    main()
