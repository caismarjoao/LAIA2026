"""Live model performance from the labels delivered on /labels (Issue #93).

Joins the prediction log with the labels table on (request_id, instance_index),
keeps one traffic mode (live by default, so sandbox is excluded) and computes
macro-F1 (the leaderboard metric), accuracy and per-class metrics:

- for a time window (default: the 24 h ending at the latest labelled prediction,
  because live labels only arrive the day after the flights);
- over time (one row per day), per model version, per airline and per origin
  airport (groups smaller than `min_samples` are left out).

Every block is compared with the always-on_time baseline computed on the same
flights. Windows use the prediction time (`predictions.received_at`, UTC).

With --log-to-mlflow (Issue #95), the all-time metrics of each model version are
also written as tags of that version in the MLflow Model Registry, prefixed with
the traffic mode (live_macro_f1, live_baseline_macro_f1, live_n_labelled, ...), so
the registry shows the live macro-F1 next to the test macro-F1 of the version.

CLI (writes report.json and CSV tables to --out):
  python -m src.monitoring.performance --db /app/logs/predictions.db --out reports/
  [--log-to-mlflow]   (uses MLFLOW_TRACKING_URI and its credentials)
"""

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from src.inference.schemas import CLASS_LABELS

LABELS = [CLASS_LABELS[k] for k in sorted(CLASS_LABELS)]
BASELINE_LABEL = "on_time"
DEFAULT_WINDOW_HOURS = 24
DEFAULT_MIN_SAMPLES = 100
GROUPS = {
    "by_model_version": "model_version",
    "by_carrier": "op_unique_carrier",
    "by_origin": "origin_airport_id",
}

_QUERY = """
SELECT p.request_id, p.instance_index, p.received_at, p.model_name, p.model_version,
       p.op_unique_carrier, p.origin_airport_id, p.prediction, l.label
FROM predictions p
LEFT JOIN labels l USING (request_id, instance_index)
WHERE p.mode = ?
"""


def load_predictions(db_path, mode: str = "live") -> pd.DataFrame:
    """Predictions of one mode with their label (NaN until /labels delivers it)."""
    # sqlite3's own context manager only ends the transaction; closing() closes it.
    with closing(sqlite3.connect(f"file:{Path(db_path)}?mode=ro", uri=True)) as conn:
        df = pd.read_sql_query(_QUERY, conn, params=(mode,))
    df["received_at"] = pd.to_datetime(df["received_at"], utc=True, format="ISO8601")
    return df


def classification_metrics(y_true, y_pred) -> dict:
    """Leaderboard metrics plus the always-on_time baseline on the same flights."""
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, zero_division=0
    )
    _, _, baseline_f1, _ = precision_recall_fscore_support(
        y_true, [BASELINE_LABEL] * len(y_true), labels=LABELS, zero_division=0
    )
    metrics = {
        "n": len(y_true),
        "macro_f1": float(f1.mean()),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "baseline_macro_f1": float(baseline_f1.mean()),
    }
    metrics["macro_f1_vs_baseline"] = metrics["macro_f1"] - metrics["baseline_macro_f1"]
    for i, label in enumerate(LABELS):
        metrics[f"precision_{label}"] = float(precision[i])
        metrics[f"recall_{label}"] = float(recall[i])
        metrics[f"f1_{label}"] = float(f1[i])
        metrics[f"support_{label}"] = int(support[i])
    return metrics


def summarize(df: pd.DataFrame) -> dict:
    """Label coverage of the predictions and metrics on the labelled ones."""
    labelled = df[df["label"].notna()]
    summary = {
        "n_predictions": len(df),
        "n_labelled": len(labelled),
        "label_coverage": len(labelled) / len(df) if len(df) else 0.0,
    }
    if len(labelled):
        summary.update(
            classification_metrics(labelled["label"], labelled["prediction"])
        )
    return summary


def window(df: pd.DataFrame, hours: float, until=None) -> pd.DataFrame:
    """Predictions in (until - hours, until]; `until` defaults to the latest labelled one."""
    if until is None:
        labelled = df.loc[df["label"].notna(), "received_at"]
        if labelled.empty:
            return df.iloc[0:0]
        until = labelled.max()
    until = pd.Timestamp(until)
    until = until.tz_localize("UTC") if until.tzinfo is None else until
    start = until - pd.Timedelta(hours=hours)
    return df[(df["received_at"] > start) & (df["received_at"] <= until)]


def by_group(df: pd.DataFrame, column: str, min_samples: int) -> pd.DataFrame:
    """One row per group with at least `min_samples` labelled flights, worst first."""
    labelled = df[df["label"].notna()]
    rows = [
        {column: key, **classification_metrics(g["label"], g["prediction"])}
        for key, g in labelled.groupby(column, dropna=False)
        if len(g) >= min_samples
    ]
    if not rows:
        return pd.DataFrame(columns=[column, "n", "macro_f1"])
    return pd.DataFrame(rows).sort_values("macro_f1").reset_index(drop=True)


def over_time(df: pd.DataFrame, freq: str = "D") -> pd.DataFrame:
    """One row per period (by prediction time) for plots of live macro-F1 over time."""
    rows = []
    for period, g in df.groupby(df["received_at"].dt.floor(freq)):
        rows.append({"period": period.isoformat(), **summarize(g)})
    return pd.DataFrame(rows)


def build_report(
    df: pd.DataFrame,
    window_hours: float = DEFAULT_WINDOW_HOURS,
    min_samples: int = DEFAULT_MIN_SAMPLES,
    freq: str = "D",
) -> tuple[dict, dict[str, pd.DataFrame]]:
    recent = window(df, window_hours)
    report = {
        "window_hours": window_hours,
        "window_start": (
            recent["received_at"].min().isoformat() if len(recent) else None
        ),
        "window_end": recent["received_at"].max().isoformat() if len(recent) else None,
        "window": summarize(recent),
        "all_time": summarize(df),
        "min_samples": min_samples,
    }
    tables = {"over_time": over_time(df, freq)}
    for name, column in GROUPS.items():
        samples = 1 if column == "model_version" else min_samples
        tables[name] = by_group(df, column, samples)
        report[f"{name}_groups_reported"] = len(tables[name])
    return report, tables


def version_tags(
    df: pd.DataFrame, mode: str, updated_at=None
) -> dict[tuple[str, str], dict[str, str]]:
    """Tags for each (model_name, model_version) from all its labelled predictions.

    Keys are prefixed with the traffic mode, so a sandbox report never overwrites
    the live tags. `labelled_from`/`labelled_until` give the prediction-time range
    the metrics cover (useful to evaluate a model only on flights after its data).
    """
    labelled = df[df["label"].notna()]
    updated_at = pd.Timestamp(updated_at or pd.Timestamp.now(tz="UTC")).isoformat()
    tags = {}
    for (name, version), g in labelled.groupby(["model_name", "model_version"]):
        m = classification_metrics(g["label"], g["prediction"])
        tags[(str(name), str(version))] = {
            f"{mode}_macro_f1": str(m["macro_f1"]),
            f"{mode}_baseline_macro_f1": str(m["baseline_macro_f1"]),
            f"{mode}_macro_f1_vs_baseline": str(m["macro_f1_vs_baseline"]),
            f"{mode}_accuracy": str(m["accuracy"]),
            f"{mode}_n_labelled": str(m["n"]),
            f"{mode}_labelled_from": g["received_at"].min().isoformat(),
            f"{mode}_labelled_until": g["received_at"].max().isoformat(),
            f"{mode}_updated_at": updated_at,
        }
    return tags


def log_to_mlflow(tags_by_version: dict, client=None) -> list[tuple[str, str]]:
    """Write the tags on each registered version; returns the versions updated.

    A version missing from the registry (e.g. deleted) is reported and skipped.
    """
    from mlflow import MlflowClient
    from mlflow.exceptions import MlflowException

    client = client or MlflowClient()
    updated = []
    for (name, version), tags in tags_by_version.items():
        try:
            for key, value in tags.items():
                client.set_model_version_tag(name, version, key, value)
        except MlflowException as e:
            print(f"  AVISO: {name} versão {version} não atualizada no MLflow: {e}")
            continue
        updated.append((name, version))
    return updated


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--db", required=True, help="prediction log (SQLite)")
    parser.add_argument("--out", required=True, help="output directory")
    parser.add_argument("--mode", default="live", choices=["live", "sandbox"])
    parser.add_argument("--window-hours", type=float, default=DEFAULT_WINDOW_HOURS)
    parser.add_argument("--min-samples", type=int, default=DEFAULT_MIN_SAMPLES)
    parser.add_argument("--freq", default="D", help="pandas period for over_time")
    parser.add_argument(
        "--log-to-mlflow",
        action="store_true",
        help="write each version's metrics as tags in the MLflow Model Registry",
    )
    args = parser.parse_args(argv)

    df = load_predictions(args.db, args.mode)
    report, tables = build_report(df, args.window_hours, args.min_samples, args.freq)
    report["mode"] = args.mode

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=2))
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False)

    w = report["window"]
    a = report["all_time"]
    print(
        f"[{args.mode}] janela {report['window_start']} .. {report['window_end']}: "
        f"{w['n_labelled']}/{w['n_predictions']} com label "
        f"(total: {a['n_labelled']}/{a['n_predictions']} = {a['label_coverage']:.0%})"
    )
    if w["n_labelled"]:
        print(
            f"  macro-F1 {w['macro_f1']:.4f} | accuracy {w['accuracy']:.4f} | "
            f"baseline (sempre on_time) {w['baseline_macro_f1']:.4f}"
        )
    print(f"Relatório em {out}/")

    if args.log_to_mlflow:
        updated = log_to_mlflow(version_tags(df, args.mode))
        listed = ", ".join(f"{n} v{v}" for n, v in updated) or "nenhuma"
        print(f"Tags {args.mode}_* escritas no MLflow: {listed}")


if __name__ == "__main__":
    main()
