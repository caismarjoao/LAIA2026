"""Common interface for every classifier (Issue #58).

All models share the same preprocessing pipeline and are selected by name,
with hyperparameters read from configs/models.yaml.
"""

from pathlib import Path

from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.data.calendar_features import derive_calendar_features
from src.data.clean_data import make_preprocessor, preprocessor
from src.data.load_data import load_config

DEFAULT_MODELS_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "models.yaml"

# Only these estimators can be built; the config file never names Python classes.
MODEL_REGISTRY = {
    "random_forest": RandomForestClassifier,
    "logistic_regression": LogisticRegression,
    "hist_gradient_boosting": HistGradientBoostingClassifier,
}

# Non-sklearn-estimator types inside the fitted pipelines that skops (used by
# mlflow.sklearn.log_model) must be told to trust. Update when adding a model.
SKOPS_TRUSTED_TYPES = [
    "numpy.dtype",
    "sklearn.tree._tree.Tree",
    "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
    "src.data.clean_data.converter_para_texto",
    "src.data.calendar_features.derive_calendar_features",
]


def load_models_config(path=DEFAULT_MODELS_CONFIG) -> dict:
    """Read the models config and check every model name is known."""
    config = dict(load_config(path))
    models = config.get("models") or {}
    unknown = sorted(set(models) - set(MODEL_REGISTRY))
    if unknown:
        raise ValueError(
            f"Unknown models in {path}: {unknown}. Known: {sorted(MODEL_REGISTRY)}"
        )
    if config.get("default_model") not in models:
        raise ValueError(f"default_model must be one of {sorted(models)}")
    untuned = sorted(set(config.get("tuning") or {}) - set(models))
    if untuned:
        raise ValueError(f"Tuning defined for unconfigured models: {untuned}")
    return config


def get_model_params(config: dict, name: str) -> dict:
    models = config["models"]
    if name not in models:
        raise ValueError(
            f"Model '{name}' is not configured. Available: {sorted(models)}"
        )
    return dict(models[name] or {})


def get_tuning_trials(config: dict, name: str) -> list[dict]:
    """Full parameter sets to try: the base params with each trial's overrides applied."""
    base = get_model_params(config, name)
    overrides = (config.get("tuning") or {}).get(name) or [{}]
    return [{**base, **(trial or {})} for trial in overrides]


def build_classifier(name: str, params: dict):
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{name}'. Known: {sorted(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[name](**params)


def build_pipeline(
    name: str, params: dict, extra_numeric=(), extra_low_card=()
) -> Pipeline:
    """Same steps for every model; the preprocessor is cloned so pipelines never share fitted state.

    `extra_*` add experimental feature columns; the default (none) is the API contract.
    """
    if extra_numeric or extra_low_card:
        preproc = make_preprocessor(numeric=extra_numeric, low_card=extra_low_card)
    else:
        preproc = clone(preprocessor)
    return Pipeline(
        steps=[
            ("calendar", FunctionTransformer(derive_calendar_features)),
            ("preprocessor", preproc),
            ("classifier", build_classifier(name, params)),
        ]
    )
