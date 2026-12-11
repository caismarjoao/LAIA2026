"""Treino multi-modelo (Issue #59): um run pai, um run nested por modelo, mesmo split."""

import io
import json

import mlflow
import numpy as np
import pandas as pd
import pytest
from mlflow import MlflowClient

from src.models import train_model
from src.models.model_factory import load_models_config

# Treina sempre todos os modelos configurados em configs/models.yaml.
MODELS = list(load_models_config()["models"])


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """Corre o train_model uma vez, num dataset sintético e com um MLflow local descartável."""
    tmp_path = tmp_path_factory.mktemp("train_multi_model")
    with pytest.MonkeyPatch.context() as monkeypatch:
        yield _run_training(tmp_path, monkeypatch)


def _run_training(tmp_path, monkeypatch):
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
        }
    )
    (tmp_path / "data" / "processed").mkdir(parents=True)
    df.to_parquet(tmp_path / "data" / "processed" / "bts.parquet")

    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(train_model, "MLFLOW_TRACKING_URI", uri)
    monkeypatch.setattr(train_model, "TRAIN_FRACTION", 1.0)
    monkeypatch.setattr(train_model, "COMPARE_RANDOM_SPLIT", False)

    train_model.main()

    mlflow.set_tracking_uri(uri)
    runs = mlflow.search_runs(experiment_names=[train_model.MLFLOW_EXPERIMENT])
    is_child = runs["tags.mlflow.parentRunId"].notna()
    return {
        "dir": tmp_path,
        "parent": runs[~is_child],
        "children": runs[is_child],
    }


def test_one_parent_and_one_nested_run_per_model(trained):
    parent, children = trained["parent"], trained["children"]
    assert len(parent) == 1
    assert sorted(children["params.model_name"]) == sorted(MODELS)
    assert (children["tags.mlflow.parentRunId"] == parent["run_id"].iloc[0]).all()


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
    assert sorted(table["model"]) == sorted(MODELS)
    assert table["test_f1_macro"].is_monotonic_decreasing
    assert set(table["run_id"]) == set(trained["children"]["run_id"])
    assert table["selected"].sum() == 1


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
        assert spec["input_features"] == train_model.input_features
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


def test_best_model_is_registered_and_champion(trained):
    children = trained["children"]
    rows = [
        {
            "run_id": r["run_id"],
            "test_f1_macro": r["metrics.test_f1_macro"],
            "model_size_mb": r["metrics.model_size_mb"],
        }
        for _, r in children.iterrows()
    ]
    expected_id = train_model.select_best(rows)["run_id"]
    best = children.set_index("run_id").loc[expected_id]
    parent = trained["parent"].iloc[0]
    assert parent["tags.best_run_id"] == expected_id
    assert parent["tags.best_model"] == best["params.model_name"]
    assert parent["params.selection_tolerance"] == str(train_model.SELECTION_TOLERANCE)

    champion = MlflowClient().get_model_version_by_alias(
        train_model.MLFLOW_REGISTERED_MODEL, "champion"
    )
    assert champion.run_id == expected_id

    summary = json.loads((trained["dir"] / "outputs" / "metrics.json").read_text())
    assert summary["best_model"] == best["params.model_name"]
    assert set(summary["models"]) == set(MODELS)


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
