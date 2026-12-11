"""Treino multi-modelo (Issues #59 e #65): um run pai, um run nested por modelo com o
mesmo split, e um run nested de retreino do vencedor, que é o registado."""

import io
import json

import mlflow
import numpy as np
import pandas as pd
import pytest
from mlflow import MlflowClient

from src.data.previous_leg_features import PREVIOUS_LEG_STATUS
from src.inference.contract import assert_model_contract
from src.inference.lookup import FEATURE_DTYPES, LOOKUP_FEATURES
from src.models import promote_model, train_model
from src.models.model_factory import get_model_params, load_models_config

# Treina sempre todos os modelos configurados em configs/models.yaml.
MODELS = list(load_models_config()["models"])


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """Corre o train_model uma vez, num dataset sintético e com um MLflow local descartável."""
    tmp_path = tmp_path_factory.mktemp("train_multi_model")
    with pytest.MonkeyPatch.context() as monkeypatch:
        yield _run_training(tmp_path, monkeypatch)


def _other_flight_columns(rng, n) -> dict:
    """As 13 features de outros voos (#54, #55), com os tipos do Parquet processado."""
    columns = {}
    for name, dtype in FEATURE_DTYPES.items():
        if name == PREVIOUS_LEG_STATUS:
            columns[name] = rng.choice([0, 1, 2], n).astype(dtype)
        elif dtype.startswith("int"):
            columns[name] = rng.integers(0, 20, n).astype(dtype)
        else:
            values = rng.normal(10, 20, n)
            values[rng.random(n) < 0.2] = np.nan  # janelas sem dados
            columns[name] = values
    return columns


def _run_training(tmp_path, monkeypatch, feature_groups=None):
    rng = np.random.default_rng(0)
    n = 2000
    dates = pd.Timestamp("2022-01-01") + pd.to_timedelta(rng.integers(0, 730, n), "D")
    df = pd.DataFrame(
        {
            "FL_DATE": [f"{d.month}/{d.day}/{d.year} 12:00:00 AM" for d in dates],
            "CRS_DEP_TIME": rng.integers(0, 2359, n),
            "DISTANCE": rng.uniform(100, 3000, n),
            "OP_UNIQUE_CARRIER": rng.choice(["AA", "WN", "DL"], n),
            "TAIL_NUM": rng.choice([f"N{i}" for i in range(30)], n),
            "ORIGIN_AIRPORT_ID": rng.choice([10135, 10397, 11292], n),
            "DEST_AIRPORT_ID": rng.choice([10135, 10397, 11292], n),
            "OP_CARRIER_FL_NUM": rng.integers(1, 200, n),
            "DELAY_CLASS": rng.choice([0, 1, 2], n, p=[0.7, 0.2, 0.1]),
            **_other_flight_columns(rng, n),
        }
    )
    (tmp_path / "data" / "processed").mkdir(parents=True)
    df.to_parquet(tmp_path / "data" / "processed" / "bts.parquet")

    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(train_model, "MLFLOW_TRACKING_URI", uri)
    monkeypatch.setattr(train_model, "TRAIN_FRACTION", 1.0)
    monkeypatch.setattr(train_model, "REFIT_FRACTION", 1.0)
    monkeypatch.setattr(train_model, "TRAIN_MODELS", [])
    monkeypatch.setattr(train_model, "COMPARE_RANDOM_SPLIT", False)
    if feature_groups is not None:
        monkeypatch.setattr(train_model, "TRAIN_FEATURE_GROUPS", feature_groups)

    train_model.main()

    mlflow.set_tracking_uri(uri)
    runs = mlflow.search_runs(experiment_names=[train_model.experiment_name()])
    is_child = runs["tags.mlflow.parentRunId"].notna()
    return {
        "dir": tmp_path,
        "n_rows": n,
        "parent": runs[~is_child],
        # Runs de seleção (um por modelo) e o run de retreino do vencedor
        "children": runs[is_child & (runs["tags.stage"] == "selection")],
        "refit": runs[is_child & (runs["tags.stage"] == "refit")],
        "baseline": runs[is_child & (runs["tags.stage"] == "baseline")],
    }


def test_one_parent_and_one_nested_run_per_model(trained):
    parent, children = trained["parent"], trained["children"]
    assert len(parent) == 1
    assert sorted(children["params.model_name"]) == sorted(MODELS)
    assert (children["tags.mlflow.parentRunId"] == parent["run_id"].iloc[0]).all()
    # Fora dos de seleção ficam só o retreino e o baseline
    assert len(trained["refit"]) == 1
    assert len(trained["baseline"]) == 1
    assert len(parent) + len(children) + len(trained["refit"]) + len(
        trained["baseline"]
    ) == len(mlflow.search_runs(experiment_names=[train_model.experiment_name()]))


def test_every_model_uses_the_same_split_and_seed(trained):
    children = trained["children"]
    for param in (
        "n_train",
        "n_val",
        "random_state",
        "train_fraction",
        "split_cutoff_date",
        "train_start_date",
        "train_end_date",
        "val_start_date",
        "val_end_date",
    ):
        assert children[f"params.{param}"].nunique() == 1, param


def test_every_model_logs_the_same_metrics(trained):
    children = trained["children"]
    for metric in (
        "test_accuracy",
        "test_f1_macro",
        "test_f1_class_0",
        "test_recall_class_2",
        "train_time_seconds",
        "model_size_mb",
    ):
        assert children[f"metrics.{metric}"].notna().all(), metric
    assert (children["metrics.model_size_mb"] > 0).all()


def test_every_model_is_logged_with_signature_and_input_example(trained):
    client = MlflowClient()
    for run_id in trained["children"]["run_id"]:
        logged = client.search_logged_models(
            experiment_ids=[trained["children"]["experiment_id"].iloc[0]],
            filter_string=f"source_run_id = '{run_id}'",
        )
        assert len(logged) == 1
        info = mlflow.models.get_model_info(logged[0].model_uri)
        assert info.signature is not None
        assert info.saved_input_example_info is not None


def test_parent_logs_comparison_table(trained):
    parent_id = trained["parent"]["run_id"].iloc[0]
    csv = mlflow.artifacts.load_text(f"runs:/{parent_id}/comparison/models.csv")
    table = pd.read_csv(io.StringIO(csv))
    baseline = train_model.BASELINE_NAME
    assert sorted(table["model"]) == sorted(MODELS + [baseline])
    assert table["test_f1_macro"].is_monotonic_decreasing
    assert set(table["run_id"]) == set(trained["children"]["run_id"]) | set(
        trained["baseline"]["run_id"]
    )
    assert table["selected"].sum() == 1
    assert not table.loc[table["model"] == baseline, "selected"].item()


def test_every_run_is_traceable_to_code_and_data(trained):
    """Issue #62: commit do código e versão dos dados em todos os runs."""
    from src.models.tracking import file_md5

    expected_md5 = file_md5(trained["dir"] / "data" / "processed" / "bts.parquet")
    runs = pd.concat([trained["parent"], trained["children"]])
    assert (runs["tags.data_md5"] == expected_md5).all()
    assert (runs["tags.data_version"] == expected_md5[:12]).all()
    assert runs["tags.git_commit"].str.len().gt(0).all()

    client = MlflowClient()
    for run_id in runs["run_id"]:
        inputs = client.get_run(run_id).inputs.dataset_inputs
        contexts = {tag.value for i in inputs for tag in i.tags}
        assert {"training", "testing"} <= contexts
        assert {i.dataset.digest for i in inputs} == {expected_md5[:12]}


def test_every_model_logs_full_evaluation_artifacts(trained):
    """Issue #62: matriz de confusão (imagem), report, subgrupos, features e config."""
    client = MlflowClient()
    for _, child in trained["children"].iterrows():
        run_id = child["run_id"]
        evaluation = {a.path for a in client.list_artifacts(run_id, "evaluation")}
        assert {
            "evaluation/confusion_matrix.png",
            "evaluation/confusion_matrix.csv",
            "evaluation/classification_report.json",
            "evaluation/classification_report.txt",
            "evaluation/metrics_by_carrier.csv",
            "evaluation/metrics_by_origin.csv",
        } <= evaluation
        config = {a.path for a in client.list_artifacts(run_id, "config")}
        assert {"config/models.yaml", "config/bts_flights_config.yaml"} <= config

        by_carrier = pd.read_csv(
            io.StringIO(
                mlflow.artifacts.load_text(
                    f"runs:/{run_id}/evaluation/metrics_by_carrier.csv"
                )
            )
        )
        assert set(by_carrier["OP_UNIQUE_CARRIER"]) == {"AA", "WN", "DL"}
        assert by_carrier["n_flights"].sum() == int(child["params.n_val"])

        spec = mlflow.artifacts.load_dict(f"runs:/{run_id}/features/feature_spec.json")
        assert spec["input_features"] == (
            train_model.model_features(train_model.TRAIN_FEATURE_GROUPS)["columns"]
        )
        assert spec["n_preprocessed_features"] == len(spec["preprocessed_features"])

        for split in ("train", "test"):
            shares = [child[f"metrics.{split}_class_share_{k}"] for k in (0, 1, 2)]
            assert sum(shares) == pytest.approx(1.0)
        assert child["metrics.test_rows"] == int(child["params.n_val"])


def test_logged_model_carries_its_encoders(trained):
    """Issue #62: o preprocessor (encoders ajustados) vai dentro do modelo registado."""
    run_id = trained["parent"]["tags.best_run_id"].iloc[0]
    logged = MlflowClient().search_logged_models(
        experiment_ids=[trained["parent"]["experiment_id"].iloc[0]],
        filter_string=f"source_run_id = '{run_id}'",
    )
    pipeline = mlflow.sklearn.load_model(logged[0].model_uri)
    preprocessor = pipeline.named_steps["preprocessor"]
    fitted = {name for name, _, _ in preprocessor.transformers_}
    assert {"num", "cat_onehot", "cat_target"} <= fitted


def _expected_best(children):
    rows = [
        {
            "run_id": r["run_id"],
            "test_f1_macro": r["metrics.test_f1_macro"],
            "model_size_mb": r["metrics.model_size_mb"],
        }
        for _, r in children.iterrows()
    ]
    expected_id = train_model.select_best(rows)["run_id"]
    return children.set_index("run_id").loc[expected_id], expected_id


def test_baseline_always_on_time_is_logged_as_reference(trained):
    """Issue #95: baseline trivial no mesmo teste, com as mesmas métricas."""
    baseline = trained["baseline"].iloc[0]
    selection = trained["children"].iloc[0]
    parent = trained["parent"].iloc[0]

    assert baseline["tags.model_name"] == train_model.BASELINE_NAME
    assert baseline["tags.mlflow.parentRunId"] == parent["run_id"]
    assert baseline["params.n_val"] == selection["params.n_val"]
    assert baseline["params.val_start_date"] == selection["params.val_start_date"]

    # Prever sempre on_time: accuracy = proporção de on_time no teste, recall 1 só nessa classe
    assert baseline["metrics.test_accuracy"] == pytest.approx(
        baseline["metrics.test_class_share_0"]
    )
    assert baseline["metrics.test_recall_class_0"] == 1.0
    f1_on_time = baseline["metrics.test_f1_class_0"]
    assert baseline["metrics.test_f1_macro"] == pytest.approx(f1_on_time / 3)

    client = MlflowClient()
    evaluation = {
        a.path for a in client.list_artifacts(baseline["run_id"], "evaluation")
    }
    assert "evaluation/confusion_matrix.png" in evaluation
    # Nunca é registado: não tem modelo guardado
    assert not client.list_artifacts(baseline["run_id"], "model")

    assert parent["tags.baseline_run_id"] == baseline["run_id"]
    assert parent["metrics.baseline_test_f1_macro"] == pytest.approx(
        baseline["metrics.test_f1_macro"]
    )
    assert parent["metrics.best_test_f1_macro_vs_baseline"] == pytest.approx(
        parent["metrics.best_test_f1_macro"] - baseline["metrics.test_f1_macro"]
    )


def test_baseline_is_never_selected():
    rows = [_row("hgb", 0.20, 16)]
    best = train_model.select_best(rows)
    assert best["run_id"] == "hgb"  # o baseline não entra nas linhas de seleção


def test_best_model_is_selected(trained):
    best, expected_id = _expected_best(trained["children"])
    parent = trained["parent"].iloc[0]
    assert parent["tags.best_run_id"] == expected_id
    assert parent["tags.best_model"] == best["params.model_name"]
    assert parent["params.selection_tolerance"] == str(train_model.SELECTION_TOLERANCE)


def test_winner_is_refit_on_all_data_with_same_hyperparameters(trained):
    """Issue #65: retreino do vencedor em treino + teste, sem métricas de teste."""
    best, expected_id = _expected_best(trained["children"])
    refit = trained["refit"].iloc[0]
    parent = trained["parent"].iloc[0]

    assert refit["tags.mlflow.parentRunId"] == parent["run_id"]
    assert refit["tags.selection_run_id"] == expected_id
    assert refit["tags.model_name"] == best["params.model_name"]
    assert parent["tags.refit_run_id"] == refit["run_id"]

    # Mesmos hiperparâmetros (os de configs/models.yaml) do run de seleção
    params = get_model_params(load_models_config(), best["params.model_name"])
    for key in params:
        assert refit[f"params.{key}"] == best[f"params.{key}"], key

    # Todos os dados: treino + teste (o split cobre o dataset inteiro)
    n_train = int(best["params.n_train_before_sampling"])
    n_val = int(best["params.n_val"])
    assert int(refit["params.n_refit"]) == trained["n_rows"] == n_train + n_val
    assert refit["params.refit_start_date"] == best["params.train_start_date"]
    assert refit["params.refit_end_date"] == best["params.val_end_date"]

    # Sem dados por ver, não há métricas de teste no run de retreino
    test_metrics = [
        c for c in refit.index if c.startswith("metrics.test_") and pd.notna(refit[c])
    ]
    assert test_metrics == []
    assert refit["metrics.train_time_seconds"] > 0


def test_registered_version_is_the_refit_model_with_tags(trained):
    """Issue #65: a versão registada vem do retreino e guarda métricas, dados e commit."""
    best, expected_id = _expected_best(trained["children"])
    refit = trained["refit"].iloc[0]
    client = MlflowClient()
    name = train_model.MLFLOW_REGISTERED_MODEL

    versions = client.search_model_versions(f"name = '{name}'")
    assert len(versions) == 1
    version = versions[0]
    assert version.run_id == refit["run_id"]

    tags = version.tags
    assert tags["selection_run_id"] == expected_id
    assert tags["refit_run_id"] == refit["run_id"]
    assert tags["parent_run_id"] == trained["parent"]["run_id"].iloc[0]
    assert tags["model_name"] == best["params.model_name"]
    assert float(tags["test_f1_macro"]) == pytest.approx(best["metrics.test_f1_macro"])
    assert float(tags["test_accuracy"]) == pytest.approx(best["metrics.test_accuracy"])
    assert tags["git_commit"] == refit["tags.git_commit"]
    assert tags["data_version"] == refit["tags.data_version"]
    assert tags["refit_n_rows"] == str(trained["n_rows"])
    assert tags["refit_date_range"] == (
        f"{refit['params.refit_start_date']}..{refit['params.refit_end_date']}"
    )
    baseline = trained["baseline"].iloc[0]
    assert tags["baseline_run_id"] == baseline["run_id"]
    assert float(tags["baseline_test_f1_macro"]) == pytest.approx(
        baseline["metrics.test_f1_macro"]
    )
    assert float(tags["test_f1_macro_vs_baseline"]) == pytest.approx(
        best["metrics.test_f1_macro"] - baseline["metrics.test_f1_macro"]
    )

    # Primeira versão: fica staging e, sem champion anterior, também champion
    for alias in ("staging", "champion"):
        assert client.get_model_version_by_alias(name, alias).version == version.version

    summary = json.loads((trained["dir"] / "outputs" / "metrics.json").read_text())
    assert summary["best_model"] == best["params.model_name"]
    assert summary["selection_run_id"] == expected_id
    assert summary["refit_run_id"] == refit["run_id"]
    assert summary["is_champion"] is True
    assert summary["baseline_test_macro_f1"] == pytest.approx(
        trained["baseline"]["metrics.test_f1_macro"].iloc[0]
    )
    assert set(summary["models"]) == set(MODELS)


def test_refit_model_carries_its_encoders(trained):
    """O modelo registado (retreinado) também leva o preprocessor ajustado."""
    pipeline = mlflow.sklearn.load_model(
        f"models:/{train_model.MLFLOW_REGISTERED_MODEL}@champion"
    )
    fitted = {name for name, _, _ in pipeline.named_steps["preprocessor"].transformers_}
    assert {"num", "cat_onehot", "cat_target"} <= fitted


# --- TRAIN_MODELS ------------------------------------------------------------


def test_resolve_model_names_empty_means_all():
    config = load_models_config()
    assert train_model.resolve_model_names(config, []) == MODELS


def test_resolve_model_names_keeps_only_requested():
    config = load_models_config()
    assert train_model.resolve_model_names(config, ["hist_gradient_boosting"]) == [
        "hist_gradient_boosting"
    ]


def test_resolve_model_names_rejects_unknown():
    with pytest.raises(ValueError, match="TRAIN_MODELS"):
        train_model.resolve_model_names(load_models_config(), ["xgboost"])


# --- champion_score / staging -----------------------------------------------


class _FakeVersion:
    def __init__(self, run_id, tags):
        self.run_id, self.tags, self.version = run_id, tags, "1"


class _FakeClient:
    """Só o necessário para champion_score: uma versão champion e o seu run."""

    def __init__(self, version_tags, run_metrics):
        self._version = _FakeVersion("run-1", version_tags)
        self._run_metrics = run_metrics
        self.aliases = {}

    def get_model_version_by_alias(self, name, alias):
        return self._version

    def get_run(self, run_id):
        class _Run:
            pass

        run = _Run()
        run.data = _Run()
        run.data.metrics = self._run_metrics
        return run

    def set_registered_model_alias(self, name, alias, version):
        self.aliases[alias] = version


def test_champion_score_reads_version_tag_first():
    client = _FakeClient({"test_f1_macro": "0.385"}, {})
    assert promote_model.champion_score("m", "test_f1_macro", client) == 0.385


def test_champion_score_falls_back_to_run_metric_for_old_versions():
    client = _FakeClient({}, {"test_f1_macro": 0.39})
    assert promote_model.champion_score("m", "test_f1_macro", client) == 0.39


def test_worse_version_becomes_staging_but_not_champion():
    client = _FakeClient({"test_f1_macro": "0.385"}, {})
    promote_model.set_staging("m", "2", client)
    promoted = promote_model.promote_if_better("m", "2", 0.380, "test_f1_macro", client)
    assert promoted is False
    assert client.aliases == {"staging": "2"}


def _row(run_id, f1, size):
    return {"run_id": run_id, "test_f1_macro": f1, "model_size_mb": size}


def test_select_best_clear_winner_wins_even_if_bigger():
    rows = [_row("rf", 0.400, 178), _row("hgb", 0.385, 16)]
    assert train_model.select_best(rows, tolerance=0.005)["run_id"] == "rf"


def test_select_best_technical_tie_prefers_lighter_model():
    rows = [_row("rf", 0.390, 178), _row("hgb", 0.385, 16), _row("lr", 0.363, 0.1)]
    assert train_model.select_best(rows, tolerance=0.005)["run_id"] == "hgb"


def test_select_best_zero_tolerance_is_pure_metric():
    rows = [_row("rf", 0.390, 178), _row("hgb", 0.385, 16)]
    assert train_model.select_best(rows, tolerance=0.0)["run_id"] == "rf"


# --- Quality gate Staging -> champion (Issue #70) ----------------------------


@pytest.fixture(scope="module")
def gated(tmp_path_factory):
    """Quatro treinos no mesmo MLflow, para exercitar o gate:

    v1: primeiro treino, sem champion -> promovido
    v2: mesmo modelo, ganho 0 < 0.002 -> rejeitado (v1 continua champion)
    v3: regras relaxadas -> promovido, v1 arquivado
    v4: o champion não consegue prever o teste -> fallback para a métrica guardada
    """
    from src.models import promotion

    tmp_path = tmp_path_factory.mktemp("promotion_gate")
    with pytest.MonkeyPatch.context() as monkeypatch:
        _run_training(tmp_path, monkeypatch)
        train_model.main()  # v2
        monkeypatch.setattr(promotion, "MIN_GAIN", -1.0)
        monkeypatch.setattr(promotion, "MAX_SUBGROUP_DROP", 1.0)
        train_model.main()  # v3

        def cannot_predict(*args, **kwargs):
            raise KeyError("CRS_DEP_TIME")

        monkeypatch.setattr(train_model, "evaluate_champion", cannot_predict)
        train_model.main()  # v4

        client = MlflowClient()
        name = train_model.MLFLOW_REGISTERED_MODEL
        versions = {
            str(v.version): client.get_model_version(name, v.version)
            for v in client.search_model_versions(f"name = '{name}'")
        }
        runs = mlflow.search_runs(
            experiment_names=[train_model.experiment_name()],
            filter_string="tags.promotion_decision != ''",
            order_by=["attributes.start_time ASC"],
        )
        yield {
            "client": client,
            "name": name,
            "versions": versions,
            "parents": runs.reset_index(drop=True),
        }


def test_gate_first_version_is_promoted_without_comparison(gated):
    v1 = gated["versions"]["1"]
    assert v1.tags["promotion_decision"] == "promoted"
    assert v1.tags["promotion_method"] == "no_champion"


def test_gate_rejects_candidate_without_enough_gain_on_same_holdout(gated):
    v2 = gated["versions"]["2"]
    assert v2.tags["promotion_decision"] == "rejected"
    assert v2.tags["promotion_method"] == "same_holdout"
    assert v2.tags["promotion_vs_version"] == "1"
    # Mesmo modelo nos mesmos dados: ganho exatamente 0
    assert float(v2.tags["promotion_gain"]) == pytest.approx(0.0)
    assert "required +0.0020" in v2.tags["promotion_reason"]

    parent = gated["parents"].iloc[1]
    decision = mlflow.artifacts.load_dict(
        f"runs:/{parent['run_id']}/promotion/decision.json"
    )
    assert decision["promote"] is False
    assert decision["candidate_f1_macro"] == pytest.approx(
        decision["champion_f1_macro"]
    )
    assert decision["n_holdout"] == int(parent["params.n_val"])
    subgroups = pd.read_csv(
        io.StringIO(
            mlflow.artifacts.load_text(
                f"runs:/{parent['run_id']}/promotion/subgroups.csv"
            )
        )
    )
    assert set(subgroups["subgroup"]) == {"carrier", "origin"}
    assert (subgroups["drop"].abs() < 1e-12).all()


def test_gate_promotes_and_archives_previous_champion(gated):
    versions = gated["versions"]
    v3 = versions["3"]
    assert v3.tags["promotion_decision"] == "promoted"
    assert v3.tags["promotion_vs_version"] == "1"

    v1 = versions["1"]
    assert v1.tags["archived"] == "true"
    assert v1.tags["replaced_by"] == "3"
    assert "archived" not in versions["2"].tags  # nunca foi champion


def test_gate_falls_back_to_stored_metric_when_champion_cannot_predict(gated):
    v4 = gated["versions"]["4"]
    assert v4.tags["promotion_method"] == "stored_metric_fallback"
    assert "could not be evaluated" in v4.tags["promotion_reason"]
    # Mesmo test_f1_macro do champion: não é maior, logo rejeitado
    assert v4.tags["promotion_decision"] == "rejected"
    champion = gated["client"].get_model_version_by_alias(gated["name"], "champion")
    staging = gated["client"].get_model_version_by_alias(gated["name"], "staging")
    assert (str(champion.version), str(staging.version)) == ("3", "4")


def test_refit_runs_only_when_the_gate_promotes(gated):
    versions = gated["versions"]
    # Promovidos (v1, v3): retreino feito; rejeitados (v2, v4): saltado, e a
    # versão é o modelo de seleção
    assert [versions[v].tags["refit"] for v in ("1", "2", "3", "4")] == [
        "done",
        "skipped_rejected",
        "done",
        "skipped_rejected",
    ]
    v2 = versions["2"]
    assert v2.tags["refit_run_id"] == "none"
    assert v2.run_id == v2.tags["selection_run_id"]
    assert versions["1"].run_id == versions["1"].tags["refit_run_id"]


def test_gate_decision_is_tagged_on_every_parent_run(gated):
    parents = gated["parents"]
    assert list(parents["tags.promotion_decision"]) == [
        "promoted",
        "rejected",
        "promoted",
        "rejected",
    ]


# --- Regras do gate (unitários) ----------------------------------------------


def _holdout():
    X = pd.DataFrame(
        {
            "OP_UNIQUE_CARRIER": ["AA"] * 6 + ["DL"] * 6,
            "ORIGIN_AIRPORT_ID": [1] * 12,
        }
    )
    y = np.array([0, 1, 2] * 4)
    return X, y


def test_compare_on_holdout_uses_the_same_flights_for_both_models():
    from src.models import promotion

    X, y = _holdout()
    perfect, all_zero = y.copy(), np.zeros_like(y)
    summary, subgroups = promotion.compare_on_holdout(
        X, y, perfect, all_zero, labels=[0, 1, 2]
    )
    assert summary["n_holdout"] == 12
    assert summary["candidate_f1_macro"] == 1.0
    assert summary["gain"] == pytest.approx(1.0 - summary["champion_f1_macro"])
    assert set(subgroups["group"].astype(str)) == {"AA", "DL", "1"}
    assert (subgroups["drop"] < 0).all()  # o candidato melhora todos


def test_decide_requires_minimum_gain():
    from src.models import promotion

    summary = {"gain": 0.001, "candidate_f1_macro": 0.386, "champion_f1_macro": 0.385}
    empty = pd.DataFrame(columns=["subgroup", "group", "n_flights", "drop"]).astype(
        {"n_flights": int, "drop": float}
    )
    assert not promotion.decide(summary, empty, min_gain=0.002)["promote"]
    assert promotion.decide(summary, empty, min_gain=0.0)["promote"]


def test_decide_blocks_degraded_important_subgroup_but_ignores_small_ones():
    from src.models import promotion

    summary = {"gain": 0.01, "candidate_f1_macro": 0.395, "champion_f1_macro": 0.385}
    subgroups = pd.DataFrame(
        {
            "subgroup": ["carrier", "carrier", "origin"],
            "group": ["AA", "XX", "10397"],
            "n_flights": [5000, 50, 2000],
            "drop": [0.005, 0.30, 0.01],
        }
    )
    ok = promotion.decide(
        summary, subgroups, min_gain=0.002, max_drop=0.02, min_flights=1000
    )
    assert ok["promote"]  # XX cai 0.30 mas só tem 50 voos
    assert ok["n_subgroups_checked"] == 2
    assert ok["worst_subgroup"]["group"] == "10397"  # o pior dos importantes

    subgroups.loc[0, "drop"] = 0.05  # AA (5000 voos) cai 0.05 > 0.02
    blocked = promotion.decide(
        summary, subgroups, min_gain=0.002, max_drop=0.02, min_flights=1000
    )
    assert not blocked["promote"]
    assert blocked["n_subgroups_degraded"] == 1
    assert "carrier=AA" in blocked["reasons"][1]


# --- Resumo para o GITHUB_STEP_SUMMARY (Issue #73) ----------------------------


def test_training_writes_markdown_summary_for_the_workflow(trained):
    summary = (trained["dir"] / "outputs" / "summary.md").read_text(encoding="utf-8")
    metrics = json.loads((trained["dir"] / "outputs" / "metrics.json").read_text())

    assert summary.startswith("## Treino multi-modelo")
    # Uma linha da tabela por modelo e pelo baseline; só o escolhido tem ✅
    for model in MODELS + [train_model.BASELINE_NAME]:
        assert f"| {model} |" in summary
    assert summary.count("✅") == 1
    assert f"| {metrics['best_model']} | ✅ |" in summary
    assert f"versão **{metrics['model_version']}**" in summary
    assert "### Quality gate: PROMOVIDO a champion" in summary  # 1.ª versão
    # O workflow só lança o deploy se o metrics.json for deste commit
    assert metrics["git_commit"] == trained["refit"]["tags.git_commit"].iloc[0]


# --- Features de outros voos (#54, #55, lookup da API #67) --------------------


def test_registered_model_uses_the_lookup_features_and_passes_the_api_contract(
    trained,
):
    """O modelo registado recebe as 13 features e a API sabe calculá-las (lookup)."""
    mlflow.set_tracking_uri(f"sqlite:///{(trained['dir'] / 'mlflow.db').as_posix()}")
    name = train_model.MLFLOW_REGISTERED_MODEL
    model = mlflow.sklearn.load_model(f"models:/{name}@champion")
    columns = list(model.feature_names_in_)
    assert set(LOOKUP_FEATURES) <= set(columns)
    assert len(columns) == len(train_model.input_features) + len(LOOKUP_FEATURES)
    # Arranque da API (#67): contrato do pedido + features do lookup
    assert sorted(assert_model_contract(model)) == sorted(LOOKUP_FEATURES)

    selection = trained["children"].iloc[0]
    spec = mlflow.artifacts.load_dict(
        f"runs:/{selection['run_id']}/features/feature_spec.json"
    )
    assert spec["input_features"] == columns
    assert PREVIOUS_LEG_STATUS in spec["low_card_categorical"]
    assert spec["other_flight_groups"] == list(train_model.OTHER_FLIGHT_GROUPS)


def test_unknown_feature_group_is_rejected():
    with pytest.raises(ValueError, match="TRAIN_FEATURE_GROUPS"):
        train_model.model_features(["previous_leg", "weather"])


def test_no_feature_groups_is_the_request_contract():
    features = train_model.model_features([])
    assert features["columns"] == train_model.input_features


@pytest.fixture(scope="module")
def lookup_vs_old_champion(tmp_path_factory):
    """v1 só com as features do pedido (o champion atual); v2 com as 13 do lookup."""
    tmp_path = tmp_path_factory.mktemp("lookup_vs_old_champion")
    from src.models import promotion

    with pytest.MonkeyPatch.context() as monkeypatch:
        # O fixture gated substitui o evaluate_champion até ao fim do módulo
        monkeypatch.setattr(
            train_model, "evaluate_champion", promotion.evaluate_champion
        )
        monkeypatch.setattr(train_model, "TRAIN_MODELS", ["hist_gradient_boosting"])
        _run_training(tmp_path, monkeypatch, feature_groups=[])  # v1
        monkeypatch.setattr(
            train_model, "TRAIN_FEATURE_GROUPS", list(train_model.OTHER_FLIGHT_GROUPS)
        )
        train_model.main()  # v2
        client = MlflowClient()
        name = train_model.MLFLOW_REGISTERED_MODEL
        yield client.get_model_version(name, "2")


def test_gate_compares_with_an_older_champion_on_the_same_holdout(
    lookup_vs_old_champion,
):
    """O champion de 8 features recebe só as suas colunas: comparação real, sem fallback."""
    v2 = lookup_vs_old_champion
    assert v2.tags["promotion_method"] == "same_holdout", v2.tags["promotion_reason"]
    assert v2.tags["promotion_vs_version"] == "1"


def test_lookup_features_go_to_their_own_experiment(lookup_vs_old_champion):
    """Modelos com e sem as features de outros voos ficam em experiments separados."""
    client = MlflowClient()
    by_version = {
        v: client.get_run(
            client.get_model_version(train_model.MLFLOW_REGISTERED_MODEL, v).tags[
                "parent_run_id"
            ]
        )
        for v in ("1", "2")
    }
    experiments = {
        v: client.get_experiment(run.info.experiment_id).name
        for v, run in by_version.items()
    }
    assert experiments == {
        "1": train_model.REQUEST_ONLY_EXPERIMENT,
        "2": train_model.LOOKUP_EXPERIMENT,
    }
    assert by_version["1"].data.tags["feature_set"] == "request"
    assert by_version["2"].data.tags["feature_set"] == (
        "request+previous_leg+origin_delays+origin_departures"
    )


def test_every_run_has_the_fixed_color_of_its_model(trained):
    """A cor no MLflow UI (tag mlflow.runColor) é a mesma em todos os treinos."""
    tag = f"tags.{train_model.RUN_COLOR_TAG}"
    for runs in (trained["children"], trained["refit"], trained["baseline"]):
        for _, run in runs.iterrows():
            assert run[tag] == train_model.RUN_COLORS[run["tags.model_name"]]
    assert (trained["parent"][tag] == train_model.PARENT_RUN_COLOR).all()


def test_experiment_name_follows_the_feature_set(monkeypatch):
    monkeypatch.setattr(train_model, "MLFLOW_EXPERIMENT", None)
    assert train_model.experiment_name([]) == "flight_delay_training"
    assert train_model.experiment_name(["previous_leg"]) == (
        "flight_delay_training_lookup"
    )
    monkeypatch.setattr(train_model, "MLFLOW_EXPERIMENT", "outro")
    assert train_model.experiment_name(["previous_leg"]) == "outro"


def test_iso_dates_match_the_per_flight_conversion():
    """As datas partilhadas por dia dão o mesmo texto que converter voo a voo."""
    raw = pd.Series(
        ["1/2/2022 12:00:00 AM", "12/31/2023 12:00:00 AM", None, "1/2/2022 12:00:00 AM"]
    )
    expected = pd.to_datetime(raw).dt.strftime("%Y-%m-%d")
    got = pd.Series(train_model.iso_dates(raw))
    assert got.tolist()[:2] == expected.tolist()[:2] == ["2022-01-02", "2023-12-31"]
    assert pd.isna(got[2]) and got[3] == "2022-01-02"

    parts = pd.DataFrame({"YEAR": [2022, 2023], "MONTH": [1, 12], "DAY": [2, 31]})
    assert train_model.iso_dates(
        parts["YEAR"] * 10000 + parts["MONTH"] * 100 + parts["DAY"], format="%Y%m%d"
    ).tolist() == ["2022-01-02", "2023-12-31"]
