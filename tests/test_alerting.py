"""Alerting as code (Issue #77): Prometheus rules, Alertmanager and the demo.

No Prometheus or Alertmanager needed: checks that the rules only use metrics
that really exist, that every alert can be routed and inhibited by name, that
the Discord webhook stays a secret, and that the deploy files agree.
"""

import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from src.monitoring import alert_demo, exporter
from tests.test_api import client, model, no_prediction_log  # noqa: F401 (fixtures)
from tests.test_monitoring_config import (
    MONITORING,
    ROOT,
    exported_metric_names,
    load_yaml,
    monitoring_metric_names,
    mounts,
)

RULE_FILES = sorted((MONITORING / "prometheus" / "rules").glob("*.yml"))
ALERTMANAGER = MONITORING / "alertmanager" / "alertmanager.yml"
METRIC_PREFIXES = ("flight_delay_", "http_", "classify_", "predictions_", "labels_")
PROMQL_WORDS = {
    "sum",
    "by",
    "rate",
    "increase",
    "and",
    "or",
    "avg_over_time",
    "time",
    "histogram_quantile",
    "le",
    "on",
    "max",
    "count",
    "vector",
}


@pytest.fixture(scope="module")
def compose():
    return load_yaml(ROOT / "deploy" / "docker-compose.vm.yml")


@pytest.fixture(scope="module")
def rules():
    result = []
    for path in RULE_FILES:
        for group in load_yaml(path)["groups"]:
            result += group["rules"]
    return result


@pytest.fixture(scope="module")
def alertmanager_config():
    return load_yaml(ALERTMANAGER)


def metric_names(expr):
    expr = re.sub(r'"[^"]*"', '""', expr)  # label values are not metrics
    expr = re.sub(r"\{[^}]*\}", "", expr)  # label names neither
    expr = re.sub(r"\[[^\]]*\]", "", expr)  # ranges
    return {
        word
        for word in re.findall(r"\b[a-zA-Z_][a-zA-Z0-9_]*\b", expr)
        if word.startswith(METRIC_PREFIXES) or word == "up"
    }


# ---------- rules ----------


def test_rule_files_cover_every_area():
    assert [p.name for p in RULE_FILES] == [
        "drift.yml",
        "performance.yml",
        "subgroups.yml",
        "system.yml",
    ]


def test_every_rule_is_complete_and_unique(rules):
    names = [rule["alert"] for rule in rules]
    assert len(names) == len(set(names)), "alert names must be unique"
    for rule in rules:
        assert rule["labels"]["severity"] in {"warning", "critical"}, rule["alert"]
        assert rule["labels"]["category"], rule["alert"]
        assert rule["annotations"]["summary"], rule["alert"]
        # A pending duration on every rule: no notification for a single blip.
        assert re.fullmatch(r"\d+[mh]", rule["for"]), rule["alert"]


def test_rules_only_use_metrics_that_exist(rules):
    known = exported_metric_names() | monitoring_metric_names()
    for rule in rules:
        used = metric_names(rule["expr"])
        assert used, f"{rule['alert']}: no metric found in {rule['expr']}"
        unknown = used - known
        assert not unknown, f"{rule['alert']}: unknown metrics {unknown}"


def test_issue_requirements_have_rules(rules):
    exprs = {rule["alert"]: rule["expr"] for rule in rules}
    assert "flight_delay_perf_macro_f1" in exprs["LiveMacroF1Drop"]  # macro-F1 drop
    assert "flight_delay_subgroup_status" in exprs["SubgroupDegradationAlert"]
    assert "flight_delay_drift_status" in exprs["InputDriftAlert"]  # drift score
    assert 'status=~"4..|5.."' in exprs["ClassifyErrorRateHigh"]  # error rate
    assert "http_request_duration_seconds_bucket" in exprs["ClassifyLatencyHigh"]


def test_model_alerts_need_enough_labelled_flights(rules):
    for rule in rules:
        if rule["labels"]["category"] == "performance" and "macro_f1" in rule["expr"]:
            assert "labelled_flights" in rule["expr"], rule["alert"]
            assert 'mode="live"' in rule["expr"], rule["alert"]


def test_retraining_signal(rules):
    retrain = {r["alert"] for r in rules if r["labels"].get("action") == "retrain"}
    assert {
        "LiveMacroF1BelowBaseline",
        "LiveMacroF1Drop",
        "SubgroupDegradationAlert",
        "InputDriftAlert",
    } <= retrain


# ---------- Prometheus and Alertmanager ----------


def test_prometheus_loads_the_rules_and_sends_to_alertmanager(compose):
    config = load_yaml(MONITORING / "prometheus" / "prometheus.yml")
    assert config["rule_files"] == ["/etc/prometheus/rules/*.yml"]
    # /etc/prometheus is the deploy/monitoring/prometheus folder.
    assert mounts(compose["services"]["prometheus"])["/etc/prometheus"] == "prometheus"
    (target,) = config["alerting"]["alertmanagers"][0]["static_configs"][0]["targets"]
    command = compose["services"]["alertmanager"]["command"]
    assert f"--web.listen-address={target}" in command
    assert target.startswith("127.0.0.1:")


def test_alertmanager_is_loopback_only(compose):
    service = compose["services"]["alertmanager"]
    assert service["network_mode"] == "host"
    assert "--cluster.listen-address=" in service["command"]  # no gossip port
    assert "--config.file=/etc/alertmanager/alertmanager.yml" in service["command"]
    paths = mounts(service)
    assert paths["/etc/alertmanager"] == "alertmanager"
    assert paths["/alertmanager"] == "alertmanager_data"
    assert "alertmanager_data" in compose["volumes"]


def test_discord_webhook_stays_a_secret(compose, alertmanager_config):
    (receiver,) = alertmanager_config["receivers"]
    (discord,) = receiver["discord_configs"]
    assert "webhook_url" not in discord
    path = Path(discord["webhook_url_file"])

    volume = next(
        v
        for v in compose["services"]["alertmanager"]["volumes"]
        if v.endswith(f":{path.parent.as_posix()}:ro")
    )
    assert volume.startswith("${ALERTMANAGER_SECRETS_DIR")

    deploy = (ROOT / "deploy" / "deploy_vm.sh").read_text(encoding="utf-8")
    assert f'webhook_file="$ALERTMANAGER_SECRETS_DIR/{path.name}"' in deploy
    cd = (ROOT / ".github" / "workflows" / "cd.yml").read_text(encoding="utf-8")
    assert "DISCORD_WEBHOOK_URL: ${{ secrets.DISCORD_WEBHOOK_URL }}" in cd

    for file in (ROOT / "deploy").rglob("*"):
        if file.is_file():
            text = file.read_text(encoding="utf-8", errors="ignore")
            assert "discord.com/api/webhooks" not in text, file


def test_every_alert_is_routed_and_inhibitions_name_real_alerts(
    rules, alertmanager_config
):
    route = alertmanager_config["route"]
    receivers = {r["name"] for r in alertmanager_config["receivers"]}
    assert route["receiver"] in receivers
    assert all(r["receiver"] in receivers for r in route.get("routes", []))
    assert route["group_by"] == ["alertname", "severity"]

    names = {rule["alert"] for rule in rules}
    for inhibit in alertmanager_config["inhibit_rules"]:
        for matcher in inhibit["source_matchers"] + inhibit["target_matchers"]:
            label, op, value = re.fullmatch(r'(\w+)(!?=)"(.*)"', matcher).groups()
            if label == "alertname":
                assert value in names, matcher


def test_exporter_runs_the_subgroup_job(compose):
    command = compose["services"]["monitoring-exporter"]["command"]
    assert "--subgroup-out=/app/logs/subgroups" in command


def test_grafana_has_an_alertmanager_datasource():
    config = load_yaml(MONITORING / "grafana/provisioning/datasources/alertmanager.yml")
    (datasource,) = config["datasources"]
    assert datasource["type"] == "alertmanager"
    assert datasource["url"] == "http://127.0.0.1:9093"


# ---------- exporter: subgroup job ----------


def test_exporter_subgroup_job(tmp_path):
    from tests.test_performance_monitoring import T0, write_db

    db = tmp_path / "predictions.db"
    write_db(db, requests=[("x", "live", T0, ["AA"], ["on_time"])], deliveries=[])
    args = exporter.parse_args(["--db", str(db)])
    exp = exporter.Exporter()
    assert "flight_delay_subgroup_last_run_success 0" in exp.metrics_text

    reference = exporter._load_subgroup_reference(args.subgroup_reference)
    assert reference is not None  # the reference shipped in src/monitoring
    exporter.run_subgroups(exp, args, reference)
    assert "flight_delay_subgroup_last_run_success 1" in exp.metrics_text

    exporter.run_subgroups(exp, args, None)
    assert "flight_delay_subgroup_last_run_success 0" in exp.metrics_text
    assert exporter._load_subgroup_reference(tmp_path / "missing.json") is None


# ---------- demo ----------


class _Recorder(BaseHTTPRequestHandler):
    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        self.server.received.append((self.path, json.loads(body)))
        self.send_response(self.server.status)
        self.end_headers()

    def log_message(self, *args):
        pass


@pytest.fixture
def fake_server():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Recorder)
    server.received, server.status = [], 200
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server, f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def test_demo_test_alert_reaches_alertmanager_api(fake_server, capsys):
    server, url = fake_server
    alert_demo.main(["test", "--alertmanager", url, "--minutes", "2"])

    ((path, payload),) = server.received
    assert path == "/api/v2/alerts"
    (alert,) = payload
    assert alert["labels"]["alertname"] == alert_demo.TEST_ALERT
    assert alert["labels"]["severity"] == "warning"
    assert alert["endsAt"] > alert["startsAt"]
    assert "Discord" in capsys.readouterr().out


def test_demo_test_alert_fails_loudly(fake_server):
    server, url = fake_server
    server.status = 400
    with pytest.raises(SystemExit):
        alert_demo.send_test_alert(url, 1)


def test_demo_errors_sends_invalid_classify_requests(fake_server):
    server, url = fake_server
    server.status = 422
    counts = alert_demo.send_errors(url, minutes=0.05, rate=2, sleep=lambda s: None)

    assert counts == {422: 6}
    assert {path for path, _ in server.received} == {"/classify"}
    assert server.received[0][1] == alert_demo.INVALID_BODY


def test_demo_invalid_body_is_rejected_by_the_api(client):  # noqa: F811 (fixture)
    response = client.post("/classify", json=alert_demo.INVALID_BODY)
    assert response.status_code == 422
