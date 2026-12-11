"""Performance metrics for Prometheus and the monitoring exporter (Issue #75)."""

import threading
import urllib.request
from datetime import timedelta

import pytest
from prometheus_client.parser import text_string_to_metric_families

from src.monitoring import exporter, performance_job
from tests.test_performance_monitoring import T0, write_db


def samples(text):
    """{(metric name, frozenset(labels)): value} of a Prometheus text exposition."""
    result = {}
    for family in text_string_to_metric_families(text):
        for s in family.samples:
            result[(s.name, frozenset(s.labels.items()))] = s.value
    return result


def value(parsed, name, **labels):
    return parsed[(f"flight_delay_perf_{name}", frozenset(labels.items()))]


@pytest.fixture
def db(tmp_path):
    """Live: AA right on every flight, UA always wrong. Sandbox: one wrong flight."""
    path = tmp_path / "predictions.db"
    live_labels = ["on_time", "moderate_delay"] * 100
    write_db(
        path,
        requests=[
            ("aa", "live", T0, ["AA"] * 200, live_labels),
            ("ua", "live", T0, ["UA"] * 200, ["on_time"] * 200),
            ("day0", "live", T0 - timedelta(days=2), ["AA"] * 10, ["on_time"] * 10),
            ("unlabelled", "live", T0, ["AA"] * 5, ["on_time"] * 5),
            ("sb", "sandbox", T0, ["DL"], ["on_time"]),
        ],
        deliveries=[
            ("aa", "live", live_labels),
            ("ua", "live", ["moderate_delay"] * 200),
            ("day0", "live", ["on_time"] * 10),
            ("sb", "sandbox", ["severe_delay"]),
        ],
    )
    return path


def test_window_and_all_time_metrics(db):
    parsed = samples(performance_job.render_metrics(db))
    window = {"mode": "live", "scope": "window"}

    assert value(parsed, "last_run_success") == 1
    # The 24 h window ends at the latest label: the day0 request is outside it.
    assert value(parsed, "labelled_flights", **window) == 400
    assert value(parsed, "predictions", **window) == 405
    assert value(parsed, "labelled_flights", mode="live", scope="all_time") == 410
    assert value(parsed, "accuracy", **window) == pytest.approx(0.5)
    assert 0 < value(parsed, "baseline_macro_f1", **window) < 1
    assert value(parsed, "window_end_timestamp_seconds", mode="live") == T0.timestamp()

    category = {**window, "category": "moderate_delay"}
    assert value(parsed, "class_true", **category) == 300
    assert value(parsed, "class_predicted", **category) == 100
    assert value(parsed, "class_recall", **category) == pytest.approx(1 / 3)


def test_sandbox_is_reported_separately(db):
    parsed = samples(performance_job.render_metrics(db))
    sandbox = {"mode": "sandbox", "scope": "window"}
    assert value(parsed, "labelled_flights", **sandbox) == 1
    assert value(parsed, "accuracy", **sandbox) == 0


def test_one_series_per_day_with_labels(db):
    parsed = samples(performance_job.render_metrics(db))
    days = {
        dict(labels)["day"]
        for name, labels in parsed
        if name == "flight_delay_perf_daily_macro_f1" and ("mode", "live") in labels
    }
    assert days == {"2026-01-08", "2026-01-10"}
    assert value(parsed, "daily_labelled_flights", mode="live", day="2026-01-08") == 10


def test_subgroups_below_min_samples_are_left_out(db):
    parsed = samples(performance_job.render_metrics(db, min_samples=150))
    carrier = {"mode": "live", "group": "carrier"}

    # AA is always right, but macro-F1 averages the 3 categories (no severe_delay).
    assert value(parsed, "group_macro_f1", key="AA", **carrier) == pytest.approx(2 / 3)
    assert value(parsed, "group_macro_f1", key="UA", **carrier) == 0
    assert value(parsed, "group_labelled_flights", key="UA", **carrier) == 200
    # 400 labelled flights from one airport; the version is always reported.
    assert (
        value(
            parsed, "group_labelled_flights", mode="live", group="origin", key="10397"
        )
        == 400
    )
    assert value(
        parsed, "group_macro_f1", mode="live", group="model_version", key="9"
    ) == pytest.approx(value(parsed, "macro_f1", mode="live", scope="window"))

    few = samples(performance_job.render_metrics(db, min_samples=500))
    assert not [n for n, labels in few if ("group", "carrier") in labels]


def test_empty_log_has_no_scores(tmp_path):
    path = tmp_path / "predictions.db"
    write_db(path, requests=[("x", "live", T0, ["AA"], ["on_time"])], deliveries=[])

    parsed = samples(performance_job.render_metrics(path, modes=["live"]))

    assert value(parsed, "labelled_flights", mode="live", scope="all_time") == 0
    assert not [n for n, _ in parsed if n == "flight_delay_perf_macro_f1"]


def test_label_values_are_escaped():
    metrics = performance_job.Metrics()
    metrics.add("group_macro_f1", {"key": 'a"b\\c'}, 0.5)
    metrics.add("group_macro_f1", {"key": "nan"}, float("nan"))  # skipped
    text = metrics.render()
    assert 'key="a\\"b\\\\c"' in text
    assert len(list(samples(text))) == 1


def test_cli_run_writes_prom_file(db, tmp_path, capsys):
    out = tmp_path / "out"
    performance_job.main(["run", "--db", str(db), "--out", str(out), "--modes", "live"])
    text = (out / "performance.prom").read_text()
    assert "flight_delay_perf_macro_f1" in text and 'mode="sandbox"' not in text
    assert "performance.prom" in capsys.readouterr().out


# ---------- exporter ----------


def test_exporter_serves_both_jobs_and_keeps_values_on_failure(db, tmp_path):
    args = exporter.parse_args(["--db", str(db), "--min-samples", "1"])
    exp = exporter.Exporter()
    text = exp.metrics_text
    assert "flight_delay_drift_last_run_success 0" in text
    assert "flight_delay_perf_last_run_success 0" in text

    exporter.run_performance(exp, args)
    assert "flight_delay_perf_last_run_success 1" in exp.metrics_text

    args.db = str(tmp_path / "missing.db")
    exporter.run_performance(exp, args)
    text = exp.metrics_text
    assert "flight_delay_perf_last_run_success 0" in text
    assert "flight_delay_perf_macro_f1" in text  # previous scores still served

    server = exporter.make_server(exp, 0, "127.0.0.1")
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}/metrics"
        with urllib.request.urlopen(url, timeout=5) as response:
            body = response.read().decode()
        assert body == exp.metrics_text
        assert samples(body)  # valid exposition format
    finally:
        server.shutdown()
        server.server_close()


def test_exporter_drift_run(db, tmp_path):
    from src.monitoring import drift
    from tests.test_drift import make_flights

    args = exporter.parse_args(["--db", str(db), "--out", str(tmp_path / "drift")])
    exp = exporter.Exporter()
    reference = drift.build_reference(make_flights(2_000, seed=0))
    exporter.run_drift(exp, args, reference)
    # Only 400 live flights in the last 24 h at most: not scored, but the run worked.
    assert "flight_delay_drift_last_run_success 1" in exp.metrics_text
    assert (tmp_path / "drift" / "drift.prom").exists()

    args.db = str(tmp_path / "missing.db")
    exporter.run_drift(exp, args, reference)
    assert "flight_delay_drift_last_run_success 0" in exp.metrics_text
