import numpy as np
import pandas as pd
import pytest
import skops.io as sio
from sklearn.exceptions import NotFittedError

from src.data.clean_data import input_features
from src.inference.contract import assert_model_contract
from src.models.model_factory import (
    SKOPS_TRUSTED_TYPES,
    build_pipeline,
    get_model_params,
    get_tuning_trials,
    load_models_config,
)

CONFIG = load_models_config()
TRIALS = [
    (name, i, params)
    for name in sorted(CONFIG["tuning"])
    for i, params in enumerate(get_tuning_trials(CONFIG, name))
]


@pytest.fixture(scope="module")
def training_data():
    n = 120
    df = pd.DataFrame(
        {
            "FL_DATE": [f"2023-{1 + i % 12:02d}-{1 + i % 28:02d}" for i in range(n)],
            "CRS_DEP_TIME": [600 + (i % 10) * 100 for i in range(n)],
            "DISTANCE": [200.0 + i for i in range(n)],
            "OP_UNIQUE_CARRIER": ["AA" if i % 2 else "DL" for i in range(n)],
            "TAIL_NUM": [f"N{100 + i % 10}AA" for i in range(n)],
            "ORIGIN_AIRPORT_ID": [10135 if i % 2 else 10397 for i in range(n)],
            "DEST_AIRPORT_ID": [11292 if i % 3 else 12892 for i in range(n)],
            "OP_CARRIER_FL_NUM": [1000 + i % 20 for i in range(n)],
        }
    )[input_features].astype(
        {
            "CRS_DEP_TIME": "float32",
            "DISTANCE": "float32",
            "ORIGIN_AIRPORT_ID": "int32",
            "DEST_AIRPORT_ID": "int32",
            "OP_CARRIER_FL_NUM": "int32",
        }
    )
    y = np.array([i % 3 for i in range(n)], dtype="int64")
    return df, y


@pytest.mark.parametrize("name", sorted(CONFIG["models"]))
def test_every_configured_model_is_servable(name, training_data):
    """Each model trains on the shared pipeline, honours the API contract and can be logged to MLflow."""
    X, y = training_data
    pipeline = build_pipeline(name, get_model_params(CONFIG, name)).fit(X, y)

    assert_model_contract(pipeline)
    assert set(pipeline.predict(X.head(10))) <= {0, 1, 2}

    untrusted = sio.get_untrusted_types(data=sio.dumps(pipeline))
    assert set(untrusted) <= set(SKOPS_TRUSTED_TYPES)


def test_pipelines_do_not_share_fitted_preprocessor(training_data):
    X, y = training_data
    first = build_pipeline("random_forest", get_model_params(CONFIG, "random_forest"))
    second = build_pipeline("random_forest", get_model_params(CONFIG, "random_forest"))
    first.fit(X, y)

    with pytest.raises(NotFittedError):
        second.named_steps["preprocessor"].transform(X)


def test_unknown_model_in_config_is_rejected(tmp_path):
    path = tmp_path / "models.yaml"
    path.write_text("default_model: svm\nmodels:\n  svm: {}\n")

    with pytest.raises(ValueError, match="Unknown models"):
        load_models_config(path)


def test_unconfigured_model_is_rejected():
    with pytest.raises(ValueError, match="not configured"):
        get_model_params(CONFIG, "xgboost")


@pytest.mark.parametrize(
    "name,trial,params", TRIALS, ids=[f"{n}-{i}" for n, i, _ in TRIALS]
)
def test_every_tuning_trial_trains(name, trial, params, training_data):
    """Catches typos/invalid values in configs/models.yaml before a long tuning run."""
    X, y = training_data
    build_pipeline(name, params).fit(X, y)


def test_tuning_trials_override_only_given_params():
    base = get_model_params(CONFIG, "random_forest")
    trials = get_tuning_trials(CONFIG, "random_forest")

    assert trials[0] == base
    no_weight = next(t for t in trials if t["class_weight"] is None)
    assert {k: v for k, v in no_weight.items() if k != "class_weight"} == {
        k: v for k, v in base.items() if k != "class_weight"
    }


def test_tuning_for_unconfigured_model_is_rejected(tmp_path):
    path = tmp_path / "models.yaml"
    path.write_text(
        "default_model: random_forest\nmodels:\n  random_forest: {}\n"
        "tuning:\n  svm:\n    - {}\n"
    )

    with pytest.raises(ValueError, match="unconfigured"):
        load_models_config(path)
