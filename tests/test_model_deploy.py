"""Automatic deployment of new champion models with rollback (Issue #74).

- deploy/model_registry.py: unit tests with a fake MLflow client and model;
- .github/workflows/deploy-model.yml: triggers, VM runner, shared concurrency;
- deploy/deploy_model.sh: every scenario run for real in bash, with fake
  `docker` and `curl` commands that simulate the Registry and the API.
"""

import importlib.util
import json
import os
import shutil
import subprocess  # nosec B404
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest
import yaml
from mlflow.exceptions import MlflowException

from src.inference.lookup import LOOKUP_FEATURES
from src.inference.schemas import MODEL_FEATURES
from tests.test_api import lookup_store  # noqa: F401 (fixture: a real lookup store)

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "deploy" / "model_registry.py"
_spec = importlib.util.spec_from_file_location("model_registry", SCRIPT)
registry = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(registry)

NAME = registry.DEFAULT_MODEL_NAME


class FakeVersion:
    def __init__(self, version):
        self.version = str(version)
        self.tags = {}


class FakeClient:
    """The Model Registry calls used by model_registry.py and promote_model.py."""

    def __init__(self, versions=(5, 6), champion=None):
        self.versions = {str(v): FakeVersion(v) for v in versions}
        self.aliases = {} if champion is None else {"champion": str(champion)}

    def get_model_version(self, name, version):
        if str(version) not in self.versions:
            raise MlflowException(f"no version {version}")
        return self.versions[str(version)]

    def get_model_version_by_alias(self, name, alias):
        if alias not in self.aliases:
            raise MlflowException(f"no alias {alias}")
        return self.versions[self.aliases[alias]]

    def set_registered_model_alias(self, name, alias, version):
        self.aliases[alias] = str(version)

    def set_model_version_tag(self, name, version, key, value):
        self.versions[str(version)].tags[key] = value


class GoodModel:
    feature_names_in_ = np.array(MODEL_FEATURES)
    classes_ = np.array([0, 1, 2])

    def predict(self, X):
        assert list(X.columns) == MODEL_FEATURES
        return np.arange(len(X)) % 3


class BrokenModel(GoodModel):
    def predict(self, X):
        raise ValueError("columns do not match the fitted pipeline")


# ---------- model_registry.py ----------


@pytest.fixture
def health_server():
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            body = self.server.body.encode()
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server, f"http://127.0.0.1:{server.server_address[1]}/health"
    server.shutdown()
    server.server_close()


def test_served_version_reads_health(health_server, capsys):
    server, url = health_server
    server.body = json.dumps({"status": "ok", "model": {"version": "7"}})
    assert registry.served_version(url) == "7"
    registry.main(["served", "--url", url])
    assert capsys.readouterr().out.strip() == "7"

    server.body = "not json"
    assert registry.served_version(url) == "none"
    assert registry.served_version("http://127.0.0.1:9/health", timeout=1) == "none"


def test_champion_version():
    assert registry.champion_version(FakeClient(champion=6)) == "6"
    assert registry.champion_version(FakeClient()) == "none"


def test_check_loads_the_version_like_the_api(capsys):
    loaded = []

    def load(uri):
        loaded.append(uri)
        return GoodModel()

    labels = registry.check_version("6", load_model=load)
    assert loaded == [f"models:/{NAME}/6"]
    assert len(labels) == len(registry.CHECK_INSTANCES)
    assert set(labels) <= {"on_time", "moderate_delay", "severe_delay"}

    with pytest.raises(ValueError):
        registry.check_version("6", load_model=lambda uri: BrokenModel())


class LookupModel(GoodModel):
    """Trained with the features from other flights (#54, #55), served after #67."""

    feature_names_in_ = np.array([*MODEL_FEATURES, *LOOKUP_FEATURES])

    def predict(self, X):
        assert list(X.columns) == list(self.feature_names_in_)
        self.seen = X
        return np.zeros(len(X), dtype=int)


def test_check_computes_the_lookup_features_like_classify(lookup_store):  # noqa: F811
    model = LookupModel()
    labels = registry.check_version("7", load_model=lambda uri: model)

    assert labels == ["on_time"] * len(registry.CHECK_INSTANCES)
    # A date with history in the store (its last date), and the features from
    # other flights computed by the lookup, as /classify does.
    assert set(model.seen["FL_DATE"].astype(str)) == {"2024-03-01"}
    assert (model.seen["PREV_LEG_STATUS"] == 0).all()  # tails not in the store
    assert (model.seen["ORIGIN_ARR_COUNT"] >= 0).all()


def test_check_fails_like_the_api_without_the_lookup_store(monkeypatch):
    monkeypatch.delenv("LOOKUP_STORE_PATH", raising=False)
    with pytest.raises(RuntimeError, match="no lookup store"):
        registry.check_version("7", load_model=lambda uri: LookupModel())


def test_check_rejects_a_leaky_model_like_the_api():
    class LeakyModel(GoodModel):
        feature_names_in_ = np.array([*MODEL_FEATURES, "ARR_DELAY"])

    with pytest.raises(Exception, match="ARR_DELAY"):
        registry.check_version("7", load_model=lambda uri: LeakyModel())


def test_check_command(monkeypatch, capsys):
    import mlflow.sklearn

    monkeypatch.setattr(mlflow.sklearn, "load_model", lambda uri: GoodModel())
    assert registry.main(["check", "6"]) == 0
    assert "OK - version 6" in capsys.readouterr().out


def test_rollback_moves_the_alias_back_and_marks_the_failed_version():
    client = FakeClient(champion=6)
    registry.main(
        ["rollback", "--to", "5", "--failed", "6", "--reason", "smoke test"], client
    )
    assert client.aliases["champion"] == "5"
    failed = client.versions["6"].tags
    assert failed["deploy_failed"] == "true"
    assert failed["deploy_failed_reason"] == "smoke test"
    assert failed["rolled_back_to"] == "5"
    assert failed["archived"] == "true"  # promote_manually archives the old champion
    assert client.versions["5"].tags["promotion_decision"] == "manual"


def test_promote_and_record_commands(capsys):
    client = FakeClient(champion=5)
    registry.main(["promote", "6"], client)
    assert client.aliases["champion"] == "6"

    registry.main(["record", "6", "deployed_image=img@sha256:abc", "run=x=y"], client)
    tags = client.versions["6"].tags
    assert tags["deployed_image"] == "img@sha256:abc"
    assert tags["run"] == "x=y" and tags["deployed_at"]

    with pytest.raises(SystemExit):
        registry.main(["record", "6", "no-equals-sign"], client)

    registry.main(["champion"], client)
    assert capsys.readouterr().out.strip().endswith("6")


# ---------- workflow ----------


def load_workflow(name):
    with open(ROOT / ".github" / "workflows" / name, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def test_workflow_runs_after_training_and_on_demand():
    workflow = load_workflow("deploy-model.yml")
    triggers = workflow[True]  # YAML 1.1 reads the key "on" as True
    assert triggers["workflow_run"]["workflows"] == ["Train"]
    assert triggers["workflow_run"]["branches"] == ["main"]
    assert set(triggers["workflow_dispatch"]["inputs"]) == {"model_version", "force"}

    (job,) = workflow["jobs"].values()
    assert "mlflow-vm" in job["runs-on"]
    assert "conclusion == 'success'" in job["if"]
    # Same group as the code deployment: never two restarts at once.
    cd_job = load_workflow("cd.yml")["jobs"]["deploy"]
    assert job["concurrency"] == cd_job["concurrency"]

    steps = {step["name"]: step for step in job["steps"]}
    assert steps["Deploy Champion"]["run"] == "bash deploy/deploy_model.sh"
    env = steps["Deploy Champion"]["env"]
    assert env["DISCORD_WEBHOOK_URL"] == "${{ secrets.DISCORD_WEBHOOK_URL }}"
    assert "MLFLOW_TRACKING_PASSWORD" in job["env"]


# ---------- deploy_model.sh scenarios ----------

FAKE_DOCKER = r"""#!/usr/bin/env bash
S="$STATE"
echo "docker $*" >> "$S/calls.log"
case "$1" in
  run)
    while [[ "$1" != "python" ]]; do shift; done
    shift 2
    cmd="$1"; shift
    cat > /dev/null
    case "$cmd" in
      served) cat "$S/served" ;;
      champion) cat "$S/champion" ;;
      check) [[ -f "$S/check_fail" ]] && exit 1; echo "OK" ;;
      rollback) echo "$2" > "$S/champion" ;;
      record) echo "$*" >> "$S/record.log" ;;
    esac ;;
  compose)
    if [[ " $* " == *" up "* ]]; then
      v=$(cat "$S/champion")
      if grep -qx "$v" "$S/bad_versions" 2>/dev/null; then
        echo unhealthy > "$S/health"; echo none > "$S/served"
      else
        echo healthy > "$S/health"; echo "$v" > "$S/served"
      fi
    elif [[ " $* " == *" ps "* ]]; then
      echo cid
    fi ;;
  inspect) cat "$S/health" ;;
  exec) cat > /dev/null; [[ -f "$S/smoke_fail_$(cat "$S/served")" ]] && exit 1; exit 0 ;;
  image|pull) exit 0 ;;
esac
"""

FAKE_CURL = r"""#!/usr/bin/env bash
S="$STATE"
if [[ " $* " == *" --config "* ]]; then
  cat > /dev/null
  while [[ $# -gt 0 ]]; do
    if [[ "$1" == "--data" ]]; then echo "$2" >> "$S/notify.log"; fi
    shift
  done
  exit 0
fi
[[ "$(cat "$S/health")" == "healthy" ]]
"""


def find_bash():
    if sys.platform == "win32":
        git_bash = Path(r"C:\Program Files\Git\bin\bash.exe")
        return str(git_bash) if git_bash.exists() else None
    return shutil.which("bash")


BASH = find_bash()
PREPEND_FAKES = (
    'FAKE="$(cygpath -u "$FAKE_BIN" 2>/dev/null || echo "$FAKE_BIN")"; '
    'PATH="$FAKE:$PATH" exec bash "$0"'
)


class FakeVM:
    """State of the fake VM and a runner for deploy_model.sh."""

    def __init__(self, state, deploy_dir, bin_dir):
        self.state, self.deploy_dir, self.bin_dir = state, deploy_dir, bin_dir

    def set(self, served, champion):
        (self.state / "served").write_text(f"{served}\n")
        (self.state / "champion").write_text(f"{champion}\n")

    def flag(self, name, content=""):
        (self.state / name).write_text(content)

    def run(self, **extra):
        env = {
            **os.environ,
            "FAKE_BIN": self.bin_dir.as_posix(),
            "STATE": self.state.as_posix(),
            "DEPLOY_DIR": self.deploy_dir.as_posix(),
            "HEALTH_ATTEMPTS": "2",
            "MLFLOW_TRACKING_USERNAME": "u",
            "MLFLOW_TRACKING_PASSWORD": "p",
            "DISCORD_WEBHOOK_URL": "https://example.invalid/webhook",
            "RUN_URL": "https://github.com/run/1",
            **extra,
        }
        env.pop("GITHUB_STEP_SUMMARY", None)
        return subprocess.run(  # nosec B603
            # Prepended inside bash (Git Bash puts its own curl first); on
            # Windows the folder is converted to a /c/... path first.
            [BASH, "-c", PREPEND_FAKES, str(ROOT / "deploy" / "deploy_model.sh")],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )

    def read(self, name):
        path = self.state / name
        return path.read_text(encoding="utf-8").strip() if path.exists() else ""

    def attempts(self):
        path = self.deploy_dir / "model-deployments.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()]

    def restarts(self):
        return self.read("calls.log").count(" up -d ")


@pytest.fixture
def vm(tmp_path):
    if BASH is None:
        pytest.skip("bash not available")
    state, deploy_dir, bin_dir = (tmp_path / d for d in ("state", "deploy", "bin"))
    for d in (state, deploy_dir, bin_dir):
        d.mkdir()
    (deploy_dir / "compose.yml").write_text("services: {}\n")
    (deploy_dir / "current-image.txt").write_text("ghcr.io/x/y-inference@sha256:abc\n")
    for name, body in (("docker", FAKE_DOCKER), ("curl", FAKE_CURL)):
        path = bin_dir / name
        path.write_text(body, newline="\n")
        path.chmod(0o755)
    (state / "health").write_text("healthy\n")
    (state / "calls.log").write_text("")

    return FakeVM(state, deploy_dir, bin_dir)


def test_nothing_to_do_when_the_champion_is_served(vm):
    vm.set(served=5, champion=5)
    result = vm.run()
    assert result.returncode == 0, result.stdout + result.stderr
    assert "already served" in result.stdout
    assert vm.restarts() == 0
    assert not (vm.deploy_dir / "model-deployments.jsonl").exists()


def test_new_champion_is_deployed_and_recorded(vm):
    vm.set(served=5, champion=6)
    result = vm.run()
    assert result.returncode == 0, result.stdout + result.stderr
    assert vm.restarts() == 1
    assert vm.read("served") == "6"
    assert (vm.deploy_dir / "current-model.txt").read_text().strip() == "6"
    (attempt,) = vm.attempts()
    assert attempt["status"] == "deployed"
    assert (attempt["from_version"], attempt["to_version"]) == ("5", "6")
    assert attempt["image"] == "ghcr.io/x/y-inference@sha256:abc"
    assert "deployed_replaced=5" in vm.read("record.log")
    assert "v6" in vm.read("notify.log")
    # The new model was loaded and checked before the API was restarted.
    calls = vm.read("calls.log")
    assert calls.index("python - check 6") < calls.index(" up -d ")


def test_broken_model_is_rolled_back_without_restarting_the_api(vm):
    vm.set(served=5, champion=6)
    vm.flag("check_fail")
    result = vm.run()
    assert result.returncode == 1
    assert vm.restarts() == 0  # no downtime
    assert vm.read("champion") == "5"
    assert "rollback --to 5 --failed 6" in vm.read("calls.log")
    assert vm.attempts()[0]["status"] == "rejected"
    assert "falhou a verificação" in vm.read("notify.log")


def test_unhealthy_api_is_rolled_back_automatically(vm):
    vm.set(served=5, champion=6)
    vm.flag("bad_versions", "6\n")
    result = vm.run()
    assert result.returncode == 1
    assert vm.restarts() == 2  # new version, then back to the previous one
    assert vm.read("champion") == "5" and vm.read("served") == "5"
    assert (vm.deploy_dir / "current-model.txt").read_text().strip() == "5"
    assert vm.attempts()[0]["status"] == "rolled_back"
    assert "Rollback automático para a v5" in vm.read("notify.log")


def test_failed_smoke_test_is_rolled_back(vm):
    vm.set(served=5, champion=6)
    vm.flag("smoke_fail_6")
    result = vm.run()
    assert result.returncode == 1
    assert vm.read("served") == "5"
    assert vm.attempts()[0]["status"] == "rolled_back"


def test_failed_rollback_is_reported(vm):
    vm.set(served=5, champion=6)
    vm.flag("bad_versions", "6\n5\n")
    result = vm.run()
    assert result.returncode == 1
    assert vm.attempts()[0]["status"] == "rollback_failed"
    assert "precisa de atenção" in vm.read("notify.log")


def test_api_down_before_is_deployed_but_has_no_rollback_target(vm):
    vm.set(served="none", champion=6)
    assert vm.run().returncode == 0
    assert vm.read("served") == "6"

    vm.set(served="none", champion=7)
    vm.flag("bad_versions", "7\n")
    assert vm.run().returncode == 1
    assert vm.attempts()[-1]["status"] == "failed"
    assert vm.restarts() == 2  # one per run, no rollback restart


def test_force_restarts_the_same_version(vm):
    vm.set(served=5, champion=5)
    result = vm.run(FORCE="true")
    assert result.returncode == 0, result.stdout + result.stderr
    assert vm.restarts() == 1
    assert vm.attempts()[0]["status"] == "deployed"


def test_no_champion_fails(vm):
    vm.set(served=5, champion="none")
    result = vm.run()
    assert result.returncode == 1
    assert "no champion" in result.stdout


def test_check_container_gets_the_lookup_store_like_the_api(vm, tmp_path):
    vm.set(served=5, champion=6)
    lookup_dir = tmp_path / "lookup"
    assert vm.run(LOOKUP_DIR=lookup_dir.as_posix()).returncode == 0
    assert "LOOKUP_STORE_PATH" not in vm.read("calls.log")  # no folder, no mount

    lookup_dir.mkdir()
    vm.set(served=5, champion=7)
    assert vm.run(LOOKUP_DIR=lookup_dir.as_posix()).returncode == 0
    check = next(c for c in vm.read("calls.log").splitlines() if "check 7" in c)
    assert "/lookup:/app/lookup:ro" in check
    assert "LOOKUP_STORE_PATH=/app/lookup/store" in check


def test_requires_a_previous_code_deployment(vm):
    vm.set(served=5, champion=6)
    (vm.deploy_dir / "current-image.txt").unlink()
    result = vm.run()
    assert result.returncode == 1
    assert "run the CD workflow first" in result.stdout
