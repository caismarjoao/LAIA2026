import json
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest
from sklearn.metrics import f1_score

from src.inference.prediction_log import PredictionLogger
from src.monitoring import performance

T0 = datetime(2026, 1, 10, 12, 0, tzinfo=timezone.utc)
MODEL = {"name": "flight-delay-classifier", "alias": "champion", "version": "9"}


def flights(carriers, origin=10397):
    return [
        {
            "FL_DATE": "2026-01-10",
            "OP_UNIQUE_CARRIER": c,
            "OP_CARRIER_FL_NUM": 100 + i,
            "ORIGIN_AIRPORT_ID": origin,
            "DEST_AIRPORT_ID": 12892,
            "CRS_DEP_TIME": 900,
        }
        for i, c in enumerate(carriers)
    ]


def write_db(path, requests, deliveries):
    """Use the API's own logger, so the tests follow the real schema.

    retention_days=0 keeps every row: the fixed dates would otherwise be purged
    as older than the 180-day retention when the logger starts.
    """
    logger = PredictionLogger(path, retention_days=0, flush_interval=0.01)
    assert logger.start()
    for request_id, mode, at, carriers, predictions in requests:
        logger.log(
            request_id=request_id,
            received_at=at,
            model_info=MODEL,
            feature_names=["FL_DATE", "OP_UNIQUE_CARRIER"],
            flights=flights(carriers),
            predictions=predictions,
            mode=mode,
        )
    logger.close()
    logger = PredictionLogger(path, retention_days=0)
    assert logger.start()
    for request_id, mode, labels in deliveries:
        logger.log_labels(
            request_id=request_id,
            mode=mode,
            received_at=T0 + timedelta(days=1),
            labels=labels,
            outcomes=[{"ARR_DELAY": None}] * len(labels),
        )
    logger.close()


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "predictions.db"
    write_db(
        path,
        requests=[
            # live, 30 h before T0: labelled
            (
                "old",
                "live",
                T0 - timedelta(hours=30),
                ["AA", "DL"],
                ["on_time", "on_time"],
            ),
            # live, in the last 24 h: labelled
            (
                "new",
                "live",
                T0,
                ["AA", "DL", "DL", "DL"],
                ["on_time", "severe_delay", "moderate_delay", "on_time"],
            ),
            # live but not labelled yet
            ("pending", "live", T0 + timedelta(hours=1), ["AA"], ["on_time"]),
            ("sbx", "sandbox", T0, ["AA"], ["severe_delay"]),
            ("manual", None, T0, ["AA"], ["severe_delay"]),
        ],
        deliveries=[
            ("old", "live", ["on_time", "severe_delay"]),
            ("new", "live", ["on_time", "severe_delay", "on_time", "on_time"]),
            ("sbx", "sandbox", ["on_time"]),
        ],
    )
    return path


def test_joins_live_predictions_with_their_labels_only(db):
    df = performance.load_predictions(db)

    assert set(df["request_id"]) == {"old", "new", "pending"}  # no sandbox, no mode
    assert df["label"].notna().sum() == 6
    new = df[df["request_id"] == "new"].sort_values("instance_index")
    assert list(new["label"]) == ["on_time", "severe_delay", "on_time", "on_time"]


def test_metrics_match_sklearn_and_include_the_baseline():
    y_true = ["on_time", "severe_delay", "on_time", "moderate_delay"]
    y_pred = ["on_time", "severe_delay", "moderate_delay", "on_time"]
    m = performance.classification_metrics(y_true, y_pred)

    labels = performance.LABELS
    assert m["macro_f1"] == pytest.approx(
        f1_score(y_true, y_pred, labels=labels, average="macro")
    )
    assert m["accuracy"] == 0.5
    assert m["baseline_macro_f1"] == pytest.approx(
        f1_score(
            y_true, ["on_time"] * 4, labels=labels, average="macro", zero_division=0
        )
    )
    assert m["recall_severe_delay"] == 1.0
    assert m["support_on_time"] == 2


def test_unlabelled_predictions_count_for_coverage_not_for_metrics(db):
    summary = performance.summarize(performance.load_predictions(db))

    assert (summary["n_predictions"], summary["n_labelled"]) == (7, 6)
    assert summary["label_coverage"] == pytest.approx(6 / 7)
    assert summary["n"] == 6


def test_window_ends_at_the_latest_labelled_prediction(db):
    df = performance.load_predictions(db)
    recent = performance.window(df, hours=24)

    # "old" is 30 h earlier and "pending" (no label yet) is after the window end.
    assert set(recent["request_id"]) == {"new"}
    explicit = performance.window(df, hours=2, until=T0 + timedelta(hours=1))
    assert set(explicit["request_id"]) == {"new", "pending"}


def test_groups_below_min_samples_are_left_out(db):
    df = performance.load_predictions(db)
    carriers = performance.by_group(df, "op_unique_carrier", min_samples=3)

    assert list(carriers["op_unique_carrier"]) == ["DL"]  # AA has only 2 labelled
    assert carriers.loc[0, "n"] == 4


def test_cli_writes_the_report(db, tmp_path):
    out = tmp_path / "report"
    performance.main(["--db", str(db), "--out", str(out), "--min-samples", "1"])

    report = json.loads((out / "report.json").read_text())
    assert report["mode"] == "live"
    assert report["window"]["n_labelled"] == 4
    assert report["all_time"]["n_labelled"] == 6
    over_time = pd.read_csv(out / "over_time.csv")
    assert list(over_time["n_predictions"]) == [2, 5]  # 9 Jan and 10 Jan (UTC)
    assert {"by_carrier.csv", "by_origin.csv", "by_model_version.csv"} <= {
        p.name for p in out.iterdir()
    }


def test_sandbox_can_be_reported_separately(db, tmp_path):
    df = performance.load_predictions(db, mode="sandbox")
    assert list(df["request_id"]) == ["sbx"]
    assert performance.summarize(df)["accuracy"] == 0.0


# --- MLflow Model Registry tags (Issue #95) ---------------------------------


class _FakeRegistry:
    """Records set_model_version_tag calls; versions in `missing` do not exist."""

    def __init__(self, missing=()):
        self.tags, self.missing = {}, set(missing)

    def set_model_version_tag(self, name, version, key, value):
        from mlflow.exceptions import MlflowException

        if (name, version) in self.missing:
            raise MlflowException(f"{name} v{version} not found")
        self.tags.setdefault((name, version), {})[key] = value


def test_version_tags_cover_all_labelled_predictions_of_each_version(db):
    df = performance.load_predictions(db)
    tags = performance.version_tags(df, "live", updated_at="2026-01-12T00:00:00Z")

    assert list(tags) == [(MODEL["name"], MODEL["version"])]
    t = tags[(MODEL["name"], MODEL["version"])]
    all_time = performance.summarize(df)
    assert float(t["live_macro_f1"]) == pytest.approx(all_time["macro_f1"])
    assert float(t["live_baseline_macro_f1"]) == pytest.approx(
        all_time["baseline_macro_f1"]
    )
    assert float(t["live_macro_f1_vs_baseline"]) == pytest.approx(
        all_time["macro_f1_vs_baseline"]
    )
    assert t["live_n_labelled"] == "6"  # "pending" has no label yet
    assert t["live_labelled_from"] == (T0 - timedelta(hours=30)).isoformat()
    assert t["live_labelled_until"] == T0.isoformat()
    assert t["live_updated_at"].startswith("2026-01-12T00:00:00")


def test_sandbox_tags_do_not_overwrite_live_tags(db):
    df = performance.load_predictions(db, mode="sandbox")
    t = performance.version_tags(df, "sandbox")[(MODEL["name"], MODEL["version"])]
    assert set(t) and all(key.startswith("sandbox_") for key in t)
    assert t["sandbox_n_labelled"] == "1"


def test_log_to_mlflow_skips_versions_missing_from_the_registry():
    tags = {("m", "1"): {"live_macro_f1": "0.4"}, ("m", "2"): {"live_macro_f1": "0.3"}}
    registry = _FakeRegistry(missing={("m", "2")})

    updated = performance.log_to_mlflow(tags, client=registry)

    assert updated == [("m", "1")]
    assert registry.tags == {("m", "1"): {"live_macro_f1": "0.4"}}


def test_cli_logs_to_mlflow_only_when_asked(db, tmp_path, monkeypatch):
    registry = _FakeRegistry()
    real = performance.log_to_mlflow
    monkeypatch.setattr(
        performance, "log_to_mlflow", lambda tags: real(tags, client=registry)
    )

    performance.main(["--db", str(db), "--out", str(tmp_path / "a")])
    assert registry.tags == {}

    performance.main(["--db", str(db), "--out", str(tmp_path / "b"), "--log-to-mlflow"])
    assert set(registry.tags) == {(MODEL["name"], MODEL["version"])}
    assert "live_macro_f1" in registry.tags[(MODEL["name"], MODEL["version"])]
