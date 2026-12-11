"""Monitoring stack as code (issue #60): deploy/monitoring and the VM compose.

No Docker needed: checks that the files parse and agree with each other and
with the metrics the API really exports, so a renamed metric or a moved file
breaks CI instead of leaving an empty dashboard on the VM.
"""

import json
import re
from pathlib import Path

import pytest
import yaml
from prometheus_client import REGISTRY

import src.inference.metrics  # noqa: F401  (registers the API metrics)
from src.monitoring import drift_job, performance_job, subgroups

ROOT = Path(__file__).resolve().parents[1]
MONITORING = ROOT / "deploy" / "monitoring"
DASHBOARDS = sorted((MONITORING / "grafana" / "dashboards").glob("*.json"))


def load_yaml(path):
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


@pytest.fixture(scope="module")
def compose():
    return load_yaml(ROOT / "deploy" / "docker-compose.vm.yml")


@pytest.fixture(scope="module")
def datasource():
    config = load_yaml(MONITORING / "grafana/provisioning/datasources/prometheus.yml")
    (prometheus,) = config["datasources"]
    return prometheus


def mounts(service):
    """Container path -> host path relative to $MONITORING_DIR."""
    result = {}
    for volume in service["volumes"]:
        # The variable itself contains ":", so remove it before splitting.
        volume = volume.replace("${MONITORING_DIR:-./monitoring}/", "")
        source, target = volume.split(":")[:2]
        result[target] = source
    return result


def exported_metric_names():
    names = {"up"}
    for family in REGISTRY.collect():
        names.add(family.name)
        names.update(
            family.name + suffix
            for suffix in ("_total", "_bucket", "_sum", "_count", "_created")
        )
    return names


def monitoring_metric_names():
    """Names src/monitoring/exporter.py serves (drift job + performance job)."""
    report = {
        "status": "ok",
        "n": 1000,
        "window_end": "2026-12-10T12:00:00+00:00",
        "run_at": "2026-12-10T12:00:00+00:00",
        "features": {
            "DISTANCE": {
                "status": "ok",
                "psi": 0.01,
                "ks_statistic": 0.02,
                "unseen_share": 0.0,
                "missing_share": 0.0,
            }
        },
    }
    names = {
        line.split()[2]
        for line in drift_job.render_metrics(report).splitlines()
        if line.startswith("# TYPE")
    }
    names.update(performance_job.PREFIX + name for name in performance_job.HELP)
    subgroup_report = {
        "n_labelled": 1000,
        "overall": {"macro_f1": 0.5},
        "insufficient_data": {"carrier": 1},
        "groups": [
            {
                "kind": "carrier",
                "group": "AA",
                "status": "ok",
                "macro_f1": 0.5,
                "local_degradation": 0.0,
                "n": 300,
            }
        ],
    }
    names.update(
        line.split()[2]
        for line in subgroups.render_metrics(subgroup_report).splitlines()
        if line.startswith("# TYPE")
    )
    return names


def panel_exprs(dashboard):
    for panel in dashboard["panels"]:
        for target in panel.get("targets", []):
            yield panel["title"], target["expr"]


# ---------- Prometheus ----------


def test_prometheus_scrapes_the_api_on_the_vm_port(compose):
    config = load_yaml(MONITORING / "prometheus" / "prometheus.yml")
    (job,) = [j for j in config["scrape_configs"] if j["job_name"] == "inference"]
    assert job["metrics_path"] == "/metrics"
    # Same port uvicorn binds in the compose command.
    assert "8080" in compose["services"]["inference"]["command"]
    assert job["static_configs"][0]["targets"] == ["127.0.0.1:8080"]


def test_prometheus_scrapes_the_monitoring_exporter(compose):
    config = load_yaml(MONITORING / "prometheus" / "prometheus.yml")
    (job,) = [
        j for j in config["scrape_configs"] if j["job_name"] == "monitoring-exporter"
    ]
    assert job["static_configs"][0]["targets"] == ["127.0.0.1:9108"]

    service = compose["services"]["monitoring-exporter"]
    command = service["command"]
    assert command[:3] == ["python", "-m", "src.monitoring.exporter"]
    assert "--host=127.0.0.1" in command and "--port=9108" in command
    assert "--db=/app/logs/predictions.db" in command
    # Same image and prediction log as the API.
    assert service["image"] == compose["services"]["inference"]["image"]
    assert mounts(service)["/app/logs"] == "prediction_logs"
    assert service["network_mode"] == "host"


def test_prometheus_is_loopback_only_and_persistent(compose):
    service = compose["services"]["prometheus"]
    assert service["network_mode"] == "host"
    assert "--web.listen-address=127.0.0.1:9090" in service["command"]
    assert "--config.file=/etc/prometheus/prometheus.yml" in service["command"]
    assert mounts(service)["/etc/prometheus"] == "prometheus"
    assert mounts(service)["/prometheus"] == "prometheus_data"
    assert "prometheus_data" in compose["volumes"]


# ---------- Grafana ----------


def test_grafana_is_provisioned_from_the_repository(compose):
    service = compose["services"]["grafana"]
    paths = mounts(service)
    assert paths["/etc/grafana/provisioning"] == "grafana/provisioning"
    assert paths["/etc/grafana/dashboards"] == "grafana/dashboards"
    assert paths["/var/lib/grafana"] == "grafana_data"
    assert "grafana_data" in compose["volumes"]

    providers = load_yaml(MONITORING / "grafana/provisioning/dashboards/dashboards.yml")
    assert providers["providers"][0]["options"]["path"] == "/etc/grafana/dashboards"

    home = service["environment"]["GF_DASHBOARDS_DEFAULT_HOME_DASHBOARD_PATH"]
    assert (MONITORING / "grafana/dashboards" / Path(home).name).is_file()


def test_grafana_requires_login(compose):
    env = compose["services"]["grafana"]["environment"]
    assert env["GF_AUTH_ANONYMOUS_ENABLED"] == "false"
    assert env["GF_USERS_ALLOW_SIGN_UP"] == "false"
    # The password comes from the deploy environment, never from the repository.
    assert env["GF_SECURITY_ADMIN_PASSWORD"] == "${GRAFANA_ADMIN_PASSWORD:-}"


def test_datasource_points_to_local_prometheus(datasource):
    assert datasource["type"] == "prometheus"
    assert datasource["url"] == "http://127.0.0.1:9090"


# ---------- Dashboards ----------


def test_there_are_the_system_model_and_alert_dashboards():
    assert [p.name for p in DASHBOARDS] == [
        "alerts.json",
        "api-system.json",
        "model-performance.json",
    ]


@pytest.mark.parametrize("path", DASHBOARDS, ids=lambda p: p.name)
def test_dashboard_is_valid_and_uses_the_provisioned_datasource(path, datasource):
    dashboard = json.loads(path.read_text(encoding="utf-8"))
    assert dashboard["uid"] and dashboard["title"]

    ids = [panel["id"] for panel in dashboard["panels"]]
    assert len(ids) == len(set(ids)), "panel ids must be unique"
    for panel in dashboard["panels"]:
        if panel["type"] == "row":
            continue
        assert panel["datasource"]["uid"] == datasource["uid"], panel["title"]
        assert panel["targets"], panel["title"]
        grid = panel["gridPos"]
        assert grid["x"] + grid["w"] <= 24, panel["title"]


@pytest.mark.parametrize("path", DASHBOARDS, ids=lambda p: p.name)
def test_dashboard_only_queries_metrics_the_api_exports(path):
    dashboard = json.loads(path.read_text(encoding="utf-8"))
    exported = exported_metric_names()
    api_metric = re.compile(
        r"\b(?:http_|classify_|predictions_|labels_|model_)[a-z0-9_]*"
    )
    for title, expr in panel_exprs(dashboard):
        # Label values in quotes (e.g. group="model_version") are not metrics.
        for name in api_metric.findall(re.sub(r'"[^"]*"', '""', expr)):
            assert name in exported, f"{title}: unknown metric {name}"


@pytest.mark.parametrize("path", DASHBOARDS, ids=lambda p: p.name)
def test_dashboard_only_queries_metrics_the_exporter_serves(path):
    dashboard = json.loads(path.read_text(encoding="utf-8"))
    served = monitoring_metric_names()
    for title, expr in panel_exprs(dashboard):
        for name in re.findall(r"\bflight_delay_[a-z0-9_]+", expr):
            assert name in served, f"{title}: unknown metric {name}"


def test_model_dashboard_covers_the_issue_requirements():
    dashboard = json.loads(
        (MONITORING / "grafana/dashboards/model-performance.json").read_text(
            encoding="utf-8"
        )
    )
    queries = " ".join(expr for _, expr in panel_exprs(dashboard))
    for needle in (
        "flight_delay_perf_macro_f1",  # overall metrics
        "flight_delay_perf_daily_macro_f1",  # per round
        'group="carrier"',  # per airline
        'group="origin"',  # per airport
        "flight_delay_drift_psi",  # drift score per feature
        "predictions_total",  # predicted class distribution over time
    ):
        assert needle in queries, needle


def test_system_dashboard_covers_the_issue_requirements():
    dashboard = json.loads(
        (MONITORING / "grafana/dashboards/api-system.json").read_text(encoding="utf-8")
    )
    queries = " ".join(expr for _, expr in panel_exprs(dashboard))
    for metric in (
        "http_requests_total",  # requests and errors
        "http_request_duration_seconds_bucket",  # latency
        "predictions_total",  # predicted class distribution
        "classify_errors_total",
    ):
        assert metric in queries
