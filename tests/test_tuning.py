import mlflow
import numpy as np
import pandas as pd
import pytest

from src.models import compare_features, compare_splits, tune_models


@pytest.fixture
def project_dir(tmp_path, monkeypatch):
    """Minimal processed dataset spanning the tuning/test cut-offs and a throwaway MLflow."""
    rng = np.random.default_rng(0)
    n = 3000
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
            "PREV_ARR_DELAY": rng.normal(0, 30, n),
            "PREV_SCHED_TURNAROUND": rng.uniform(30, 300, n),
            "PREV_GROUND_SLACK": rng.uniform(-30, 300, n),
            "PREV_LEG_STATUS": rng.choice([0, 1, 2], n),
            "ORIGIN_ARR_COUNT": rng.integers(0, 50, n),
            "ORIGIN_ARR_DELAY_MEAN": rng.normal(5, 20, n),
            "ORIGIN_ARR_DELAY_MAX": rng.uniform(0, 200, n),
            "ORIGIN_ARR_DELAYED_SHARE": rng.uniform(0, 1, n),
            "ORIGIN_DEP_COUNT": rng.integers(0, 50, n),
            "ORIGIN_DEP_DELAY_MEAN": rng.normal(5, 20, n),
            "ORIGIN_DEP_DELAY_MAX": rng.uniform(0, 200, n),
            "ORIGIN_DEP_DELAYED_SHARE": rng.uniform(0, 1, n),
            "ORIGIN_TAXI_OUT_MEAN": rng.uniform(5, 40, n),
        }
    )
    (tmp_path / "data" / "processed").mkdir(parents=True)
    df.to_parquet(tmp_path / "data" / "processed" / "bts.parquet")

    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(tune_models, "MLFLOW_TRACKING_URI", uri)
    monkeypatch.setattr(compare_splits, "MLFLOW_TRACKING_URI", uri)
    monkeypatch.setattr(compare_features, "MLFLOW_TRACKING_URI", uri)
    monkeypatch.setattr(tune_models, "TUNE_FRACTION", 1.0)
    monkeypatch.setattr(tune_models, "FINAL_TRAIN_FRACTION", 1.0)
    monkeypatch.setattr(compare_splits, "TRAIN_FRACTION", 1.0)
    monkeypatch.setattr(compare_features, "TRAIN_FRACTION", 1.0)
    return uri


def test_tuning_logs_every_trial_and_one_test_run_per_model(project_dir, monkeypatch):
    monkeypatch.setenv("TUNE_MODELS", "logistic_regression")
    tune_models.main()

    mlflow.set_tracking_uri(project_dir)
    runs = mlflow.search_runs(experiment_names=[tune_models.EXPERIMENT])
    stages = runs["params.stage"].value_counts().to_dict()
    n_trials = len(
        tune_models.get_tuning_trials(
            tune_models.load_models_config(), "logistic_regression"
        )
    )
    assert stages == {"tuning": n_trials, "final": 1}
    assert runs["metrics.val_f1_macro"].notna().sum() == n_trials


def test_split_comparison_logs_three_scenarios(project_dir, monkeypatch):
    monkeypatch.setenv("MODEL_TYPE", "logistic_regression")
    compare_splits.main()

    mlflow.set_tracking_uri(project_dir)
    runs = mlflow.search_runs(experiment_names=[compare_splits.EXPERIMENT])
    assert set(runs["params.scenario"].dropna()) == {
        "A_random_split_estimate",
        "B_temporal_split_estimate",
        "C_actual_future",
    }


@pytest.mark.parametrize(
    "groups,expected_column",
    [
        ("previous_leg", "PREV_GROUND_SLACK"),
        ("previous_leg,origin_delays", "ORIGIN_ARR_DELAYED_SHARE"),
        ("origin_delays,origin_departures", "ORIGIN_TAXI_OUT_MEAN"),
    ],
)
def test_feature_comparison_trains_baseline_and_extended_model(
    project_dir, monkeypatch, groups, expected_column
):
    monkeypatch.setenv("MODEL_TYPE", "logistic_regression")
    monkeypatch.setenv("FEATURE_GROUP", groups)
    compare_features.main()

    mlflow.set_tracking_uri(project_dir)
    runs = mlflow.search_runs(experiment_names=[compare_features.EXPERIMENT])
    assert set(runs["params.variant"].dropna()) == {"baseline", f"baseline+{groups}"}
    extended = runs[runs["params.variant"] == f"baseline+{groups}"]
    assert expected_column in extended["params.features"].item()
