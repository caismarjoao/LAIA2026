"""Live performance per airline and origin airport, and local degradation (Issue #71).

The evaluation can degrade one airline or airport while the overall metric stays
stable. For every subgroup with enough labelled live flights in the window:

  local_degradation = (reference_group - live_group) - (reference_all - live_all)

with macro-F1 (the leaderboard metric). The reference is the champion's macro-F1
on the temporal test set of training, per group and overall
(subgroup_reference.json). Subtracting the overall drop keeps a bad day for
everyone (weather, seasonality) from flagging every group: only a group that
drops MORE than the rest is flagged. A group without a reference (new airport,
or too few flights in the test set) is compared with the overall reference.

Thresholds were calibrated on natural variation, with no degradation injected
(docs/subgroup_monitoring.md; scripts/calibrate_subgroup_thresholds.py): with at
least 200 labelled flights per group, local_degradation >= 0.15 happened on <= 0.7%
of group-days (alert) and >= 0.10 on 2-3% (warn). Below 200 flights the noise
is too high to score a group (insufficient_data).

Only live traffic is used (sandbox excluded). The window is the one of
performance.py: the 24 h ending at the latest labelled prediction.

Each run writes to --out: subgroups_report.json (latest), subgroups.csv
(groups of the window, worst first), subgroups_history.csv (one row per group
and run: the report per round) and subgroups.prom (Prometheus text format).

CLI:
  python -m src.monitoring.subgroups reference            # training env + MLflow
  python -m src.monitoring.subgroups run --db /app/logs/predictions.db
  python -m src.monitoring.subgroups serve --db /app/logs/predictions.db --port 9109
"""

import argparse
import csv
import json
import logging
import threading
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.monitoring import performance
from src.monitoring.drift_job import make_server

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REFERENCE = PROJECT_ROOT / "src" / "monitoring" / "subgroup_reference.json"
DEFAULT_OUT = PROJECT_ROOT / "reports" / "subgroups"
DEFAULT_DATA = PROJECT_ROOT / "data" / "processed" / "bts.parquet"
DEFAULT_INTERVAL = 3600
DEFAULT_PORT = 9109

MIN_SAMPLES = 200
WARN = 0.10
ALERT = 0.15
# Groups need this many test flights for their reference to be kept.
REFERENCE_MIN_SAMPLES = 1000
STATUS_VALUE = {"ok": 0, "warn": 1, "alert": 2}

# kind -> (column in the prediction log, column in the training data)
SUBGROUPS = {
    "carrier": ("op_unique_carrier", "OP_UNIQUE_CARRIER"),
    "origin": ("origin_airport_id", "ORIGIN_AIRPORT_ID"),
}
GROUP_COLUMNS = [
    "kind",
    "group",
    "n",
    "macro_f1",
    "reference_macro_f1",
    "reference_source",
    "local_degradation",
    "status",
]
HISTORY_COLUMNS = ["run_at", "window_start", "window_end", *GROUP_COLUMNS]


def group_key(kind: str, value) -> str | None:
    """Same key in the reference and in the log: 'AA', '10397' (not '10397.0')."""
    if pd.isna(value) or str(value).strip() == "":
        return None
    if kind == "origin":
        return str(int(float(value)))
    return str(value).strip().upper()


# --- Reference (training environment) ---------------------------------------
def build_reference(
    groups: pd.DataFrame, y_true, y_pred, labels, model_info: dict | None = None
) -> dict:
    """Macro-F1 overall and per group on the test set (one column per SUBGROUPS kind).

    Uses tracking.subgroup_metrics (#62), the same computation logged in MLflow.
    Imported here: it needs matplotlib, which the inference image does not have.
    """
    from sklearn.metrics import f1_score

    from src.models.tracking import subgroup_metrics

    reference = {
        "model": model_info or {},
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "min_samples": REFERENCE_MIN_SAMPLES,
        "overall": {
            "n": len(y_true),
            "macro_f1": float(
                f1_score(
                    y_true, y_pred, labels=labels, average="macro", zero_division=0
                )
            ),
        },
        "groups": {},
    }
    for kind, (_, column) in SUBGROUPS.items():
        table = subgroup_metrics(groups[column], y_true, y_pred, labels)
        table = table[table["n_flights"] >= REFERENCE_MIN_SAMPLES]
        reference["groups"][kind] = {
            group_key(kind, row[column]): {
                "n": int(row["n_flights"]),
                "macro_f1": float(row["f1_macro"]),
            }
            for _, row in table.iterrows()
        }
    return reference


def reference_from_champion(data_path: Path, split_date: str) -> dict:
    """Champion (MLflow Registry) predictions on the temporal test set of training."""
    from src.inference.model_loader import load_registered_model
    from src.models.split import temporal_date_split
    from src.models.train_model import load_dataset

    model, info = load_registered_model()
    columns = list(model.feature_names_in_)  # pre-#51 champions: calendar columns
    df = load_dataset(data_path, extra_columns=columns)
    _, test, split_info = temporal_date_split(df, split_date=split_date)
    y_pred = model.predict(test[columns])
    info.update({k: split_info[k] for k in ("val_start_date", "val_end_date")})
    return build_reference(test, test["DELAY_CLASS"], y_pred, [0, 1, 2], info)


def load_reference(path) -> dict:
    return json.loads(Path(path).read_text())


# --- Live evaluation (inference environment) --------------------------------
def classify(local_degradation: float, warn: float = WARN, alert: float = ALERT):
    if local_degradation >= alert:
        return "alert"
    if local_degradation >= warn:
        return "warn"
    return "ok"


def evaluate(
    window_df: pd.DataFrame,
    reference: dict,
    min_samples: int = MIN_SAMPLES,
    warn: float = WARN,
    alert: float = ALERT,
) -> dict:
    """Local degradation of every group with >= min_samples labelled flights."""
    labelled = window_df[window_df["label"].notna()]
    overall_ref = reference["overall"]["macro_f1"]
    result = {
        "n_labelled": len(labelled),
        "min_samples": min_samples,
        "thresholds": {"warn": warn, "alert": alert},
        "reference_model": reference.get("model", {}),
        "overall": {"reference_macro_f1": overall_ref},
        "insufficient_data": {},
        "groups": [],
        "status": "ok",
    }
    if labelled.empty:
        result["status"] = "insufficient_data"
        return result

    overall = performance.classification_metrics(
        labelled["label"], labelled["prediction"]
    )["macro_f1"]
    overall_drop = overall_ref - overall
    result["overall"].update(macro_f1=overall, drop=overall_drop)

    for kind, (column, _) in SUBGROUPS.items():
        keys = labelled[column].map(lambda v, k=kind: group_key(k, v))
        refs = reference["groups"].get(kind, {})
        small = 0
        for key, g in labelled.groupby(keys):
            if len(g) < min_samples:
                small += 1
                continue
            f1 = performance.classification_metrics(g["label"], g["prediction"])[
                "macro_f1"
            ]
            ref = refs.get(key)
            ref_f1 = ref["macro_f1"] if ref else overall_ref
            degradation = (ref_f1 - f1) - overall_drop
            result["groups"].append(
                {
                    "kind": kind,
                    "group": key,
                    "n": len(g),
                    "macro_f1": f1,
                    "reference_macro_f1": ref_f1,
                    "reference_source": "group" if ref else "overall",
                    "local_degradation": degradation,
                    "status": classify(degradation, warn, alert),
                }
            )
        result["insufficient_data"][kind] = small

    result["groups"].sort(key=lambda row: -row["local_degradation"])
    statuses = {row["status"] for row in result["groups"]}
    result["status"] = next(
        (s for s in ("alert", "warn") if s in statuses),
        "ok" if result["groups"] else "insufficient_data",
    )
    return result


def run_once(db_path, reference, window_hours, mode, out_dir, min_samples=MIN_SAMPLES):
    df = performance.load_predictions(db_path, mode)
    recent = performance.window(df, window_hours)
    report = evaluate(recent, reference, min_samples)
    report.update(
        run_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        mode=mode,
        window_hours=window_hours,
        window_start=recent["received_at"].min().isoformat() if len(recent) else None,
        window_end=recent["received_at"].max().isoformat() if len(recent) else None,
    )
    if out_dir is not None:
        write_outputs(report, Path(out_dir))
    return report


# --- Outputs -----------------------------------------------------------------
def render_metrics(report: dict | None, last_run_ok: bool = True) -> str:
    """Prometheus text exposition (thresholds included for the dashboards)."""
    metrics: dict[str, tuple[str, list]] = {}

    def add(name, help_text, labels, value):
        metrics.setdefault(f"flight_delay_subgroup_{name}", (help_text, []))[1].append(
            (labels, value)
        )

    add("last_run_success", "1 if the last run succeeded", {}, int(last_run_ok))
    for level, value in (("warn", WARN), ("alert", ALERT)):
        add("threshold", "Local degradation thresholds", {"level": level}, value)
    if report is not None:
        add(
            "window_labelled_flights", "Labelled live flights", {}, report["n_labelled"]
        )
        if "macro_f1" in report["overall"]:
            add(
                "overall_macro_f1",
                "Live macro-F1, all flights",
                {},
                report["overall"]["macro_f1"],
            )
        for kind, count in report["insufficient_data"].items():
            add(
                "insufficient_groups", "Groups under min_samples", {"kind": kind}, count
            )
        for row in report["groups"]:
            labels = {"kind": row["kind"], "group": row["group"]}
            add("status", "0 ok, 1 warn, 2 alert", labels, STATUS_VALUE[row["status"]])
            add("macro_f1", "Live macro-F1 of the group", labels, row["macro_f1"])
            add(
                "local_degradation",
                "Drop beyond the overall drop",
                labels,
                row["local_degradation"],
            )
            add("labelled_flights", "Labelled flights of the group", labels, row["n"])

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
    _write_atomic(out_dir / "subgroups_report.json", json.dumps(report, indent=2))
    _write_atomic(out_dir / "subgroups.prom", render_metrics(report))
    pd.DataFrame(report["groups"], columns=GROUP_COLUMNS).to_csv(
        out_dir / "subgroups.csv", index=False
    )
    history = out_dir / "subgroups_history.csv"
    is_new = not history.exists()
    context = {k: report[k] for k in ("run_at", "window_start", "window_end")}
    with history.open("a", newline="") as fh:
        writer = csv.DictWriter(fh, HISTORY_COLUMNS, extrasaction="ignore")
        if is_new:
            writer.writeheader()
        writer.writerows({**context, **row} for row in report["groups"])


# --- CLI -----------------------------------------------------------------------
def serve(args) -> None:
    reference = load_reference(args.reference)
    server = make_server(args.port)
    server.metrics_text = render_metrics(None, last_run_ok=False)
    stop = threading.Event()

    def loop():
        while True:
            try:
                report = run_once(
                    args.db, reference, args.window_hours, args.mode, args.out
                )
                server.metrics_text = render_metrics(report)
                logger.info("Subgroup run: %s", report["status"])
            except Exception:
                # Keep the last values; last_run_success tells Prometheus it failed.
                logger.exception("Subgroup run failed")
                server.metrics_text = server.metrics_text.replace(
                    "flight_delay_subgroup_last_run_success 1",
                    "flight_delay_subgroup_last_run_success 0",
                )
            if stop.wait(args.interval):
                return

    threading.Thread(target=loop, name="subgroup-job", daemon=True).start()
    logger.info("Subgroup metrics on :%d/metrics every %ds", args.port, args.interval)
    try:
        server.serve_forever()
    finally:
        stop.set()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    ref = sub.add_parser(
        "reference", help="champion macro-F1 per group on the test set"
    )
    ref.add_argument("--data", default=DEFAULT_DATA)
    ref.add_argument("--split-date", default="2023-07-01")
    ref.add_argument("--out", default=DEFAULT_REFERENCE)
    for name in ("run", "serve"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--db", required=True, help="predictions.db (SQLite)")
        cmd.add_argument("--reference", default=DEFAULT_REFERENCE)
        cmd.add_argument("--out", default=DEFAULT_OUT)
        cmd.add_argument(
            "--window-hours", type=float, default=performance.DEFAULT_WINDOW_HOURS
        )
        cmd.add_argument("--mode", default="live", choices=["live", "sandbox"])
        if name == "serve":
            cmd.add_argument("--interval", type=int, default=DEFAULT_INTERVAL)
            cmd.add_argument("--port", type=int, default=DEFAULT_PORT)
        else:
            cmd.add_argument("--min-samples", type=int, default=MIN_SAMPLES)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    if args.command == "reference":
        reference = reference_from_champion(Path(args.data), args.split_date)
        Path(args.out).write_text(json.dumps(reference, indent=2))
        print(f"Reference ({reference['model']}) written to {args.out}")
        return
    if args.command == "serve":
        serve(args)
        return
    report = run_once(
        args.db,
        load_reference(args.reference),
        args.window_hours,
        args.mode,
        args.out,
        args.min_samples,
    )
    print(
        f"[{args.mode}] {report['status']} | {report['n_labelled']} labelled | "
        f"{len(report['groups'])} groups scored (>= {report['min_samples']} flights)"
    )
    for row in report["groups"][:10]:
        print(
            f"  {row['kind']:7s} {row['group']:>6s} n={row['n']:<5d} "
            f"macro-F1 {row['macro_f1']:.3f} (ref {row['reference_macro_f1']:.3f}) "
            f"local {row['local_degradation']:+.3f} {row['status']}"
        )


if __name__ == "__main__":
    main()
