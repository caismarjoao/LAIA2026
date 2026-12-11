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


def test_there_is_a_system_dashboard():
    assert [p.name for p in DASHBOARDS] == ["api-system.json"]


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
        for name in api_metric.findall(expr):
            assert name in exported, f"{title}: unknown metric {name}"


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
