"""Baseline vs baseline + new feature group(s), same model and temporal split (#55, #54).

Experimental only: models are not registered, because the API does not send
these columns yet (they need the previous-flight lookup, #61).

Usage: python -m src.models.compare_features
  FEATURE_GROUP=previous_leg | origin_delays | origin_departures | previous_leg,origin_delays
  MODEL_TYPE=<default_model>  TRAIN_FRACTION=0.2  SPLIT_DATE=2023-07-01
"""

import os
import time
from pathlib import Path

import mlflow
import pandas as pd

from src.data.clean_data import input_features
from src.data.origin_delay_features import (
    ORIGIN_DELAY_FEATURES,
    ORIGIN_DEPARTURE_FEATURES,
)
from src.data.previous_leg_features import PREVIOUS_LEG_NUMERIC, PREVIOUS_LEG_STATUS
from src.models.model_factory import (
    build_pipeline,
    get_model_params,
    load_models_config,
)
from src.models.split import DEFAULT_SPLIT_DATE, temporal_date_split
from src.models.train_model import (
    MLFLOW_TRACKING_URI,
    RANDOM_STATE,
    load_dataset,
    log_evaluation,
)

FEATURE_GROUPS = {
    "previous_leg": {
        "numeric": PREVIOUS_LEG_NUMERIC,
        "low_card": [PREVIOUS_LEG_STATUS],
    },
    "origin_delays": {"numeric": ORIGIN_DELAY_FEATURES, "low_card": []},
    "origin_departures": {"numeric": ORIGIN_DEPARTURE_FEATURES, "low_card": []},
}

SPLIT_DATE = os.environ.get("SPLIT_DATE", DEFAULT_SPLIT_DATE)
TRAIN_FRACTION = float(os.environ.get("TRAIN_FRACTION", "0.2"))
EXPERIMENT = os.environ.get("MLFLOW_FEATURES_EXPERIMENT", "flight_delay_features")
REPORTED = [
    "f1_macro",
    "balanced_accuracy",
    "accuracy",
    "recall_class_1",
    "recall_class_2",
]


def main():
    # One group or several, comma-separated (e.g. "previous_leg,origin_delays").
    group_name = os.environ.get("FEATURE_GROUP", "previous_leg").replace(" ", "")
    names = group_name.split(",")
    unknown = sorted(set(names) - set(FEATURE_GROUPS))
    if unknown:
        raise ValueError(
            f"Unknown FEATURE_GROUP {unknown}. Known: {sorted(FEATURE_GROUPS)}"
        )
    group = {
        kind: [col for name in names for col in FEATURE_GROUPS[name][kind]]
        for kind in ("numeric", "low_card")
    }
    extra = [*group["numeric"], *group["low_card"]]

    config = load_models_config()
    model = os.environ.get("MODEL_TYPE") or config["default_model"]
    params = get_model_params(config, model)

    df = load_dataset(Path.cwd() / "data" / "processed" / "bts.parquet", extra)
    train_df, test_df, split_info = temporal_date_split(df, split_date=SPLIT_DATE)
    del df
    if TRAIN_FRACTION < 1:
        train_df = train_df.sample(frac=TRAIN_FRACTION, random_state=RANDOM_STATE)

    variants = {
        "baseline": (input_features, {}),
        f"baseline+{group_name}": (
            input_features + extra,
            {"extra_numeric": group["numeric"], "extra_low_card": group["low_card"]},
        ),
    }

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)
    rows = []
    with mlflow.start_run(run_name=f"features_{group_name}_{model}"):
        mlflow.log_params(
            {
                "model_name": model,
                "feature_group": group_name,
                "extra_features": extra,
                "train_fraction": TRAIN_FRACTION,
                "n_train": len(train_df),
                "n_test": len(test_df),
                **split_info,
            }
        )
        for variant, (columns, extra_kwargs) in variants.items():
            print(f"-> {variant}...")
            with mlflow.start_run(run_name=variant, nested=True):
                mlflow.log_params({**params, "variant": variant, "features": columns})
                pipeline = build_pipeline(model, params, **extra_kwargs)
                start = time.perf_counter()
                pipeline.fit(train_df[columns], train_df["DELAY_CLASS"])
                mlflow.log_metric("train_time_seconds", time.perf_counter() - start)
                y_pred = pipeline.predict(test_df[columns])
                metrics = log_evaluation(test_df["DELAY_CLASS"], y_pred, prefix="test")
            rows.append(
                {"variant": variant} | {m: metrics[f"test_{m}"] for m in REPORTED}
            )

        table = pd.DataFrame(rows)
        table["delta_f1_macro"] = table["f1_macro"] - table.loc[0, "f1_macro"]
        mlflow.log_text(table.to_csv(index=False), "feature_comparison.csv")

    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
