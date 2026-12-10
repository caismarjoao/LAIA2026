"""Class imbalance and light hyperparameter tuning (Issue #64).

Every split is temporal, so no future information reaches training:
  tuning train : FL_DATE <  TUNE_CUTOFF                (default 2022-01 .. 2023-03)
  tuning val   : TUNE_CUTOFF <= FL_DATE < SPLIT_DATE   (2023-04 .. 2023-06) -> choose params
  test         : FL_DATE >= SPLIT_DATE                 (2023-07 .. 2023-12) -> best trial only

The test period is never used to choose parameters. Each trial is a nested MLflow
run; nothing is registered or promoted here (that is #65).

Usage: python -m src.models.tune_models
  TUNE_MODELS=random_forest,hist_gradient_boosting  (default: all configured models)
  TUNE_FRACTION=0.1  FINAL_TRAIN_FRACTION=0.2  TUNE_CUTOFF=2023-04-01  SPLIT_DATE=2023-07-01
"""

import os
import time
from pathlib import Path

import mlflow
import pandas as pd

from src.data.clean_data import input_features
from src.models.model_factory import (
    build_pipeline,
    get_model_params,
    get_tuning_trials,
    load_models_config,
)
from src.models.split import DEFAULT_SPLIT_DATE, temporal_date_split
from src.models.train_model import (
    MLFLOW_TRACKING_URI,
    RANDOM_STATE,
    load_dataset,
    log_evaluation,
)

TUNE_CUTOFF = os.environ.get("TUNE_CUTOFF", "2023-04-01")
SPLIT_DATE = os.environ.get("SPLIT_DATE", DEFAULT_SPLIT_DATE)
TUNE_FRACTION = float(os.environ.get("TUNE_FRACTION", "0.1"))
FINAL_TRAIN_FRACTION = float(os.environ.get("FINAL_TRAIN_FRACTION", "0.2"))
EXPERIMENT = os.environ.get("MLFLOW_TUNING_EXPERIMENT", "flight_delay_tuning")

REPORTED_METRICS = [
    "f1_macro",
    "balanced_accuracy",
    "accuracy",
    "recall_class_1",
    "recall_class_2",
]


def sample(df: pd.DataFrame, frac: float) -> pd.DataFrame:
    return df if frac >= 1 else df.sample(frac=frac, random_state=RANDOM_STATE)


def class_shares(y: pd.Series, prefix: str) -> dict:
    shares = y.value_counts(normalize=True).sort_index()
    return {f"{prefix}_class_share_{int(k)}": float(v) for k, v in shares.items()}


def overrides(base: dict, params: dict) -> str:
    changed = {k: v for k, v in params.items() if base.get(k, "<unset>") != v}
    return ", ".join(f"{k}={v}" for k, v in changed.items()) or "base"


def fit_and_evaluate(name, params, train_df, eval_df, prefix) -> dict:
    pipeline = build_pipeline(name, params)
    start = time.perf_counter()
    pipeline.fit(train_df[input_features], train_df["DELAY_CLASS"])
    train_time = time.perf_counter() - start
    mlflow.log_metric("train_time_seconds", train_time)
    y_pred = pipeline.predict(eval_df[input_features])
    metrics = log_evaluation(eval_df["DELAY_CLASS"], y_pred, prefix=prefix)
    return {
        "train_time_s": round(train_time, 1),
        **{m: metrics[f"{prefix}_{m}"] for m in REPORTED_METRICS},
    }


def main():
    config = load_models_config()
    requested = os.environ.get("TUNE_MODELS") or ",".join(config["models"])
    model_names = [m.strip() for m in requested.split(",") if m.strip()]
    for name in model_names:
        get_model_params(config, name)  # fail fast on typos

    print("1. A carregar os dados pré-processados...")
    df = load_dataset(Path.cwd() / "data" / "processed" / "bts.parquet")
    train_all, test_df, split_info = temporal_date_split(df, split_date=SPLIT_DATE)
    tune_train, tune_val, tune_info = temporal_date_split(
        train_all, split_date=TUNE_CUTOFF
    )
    del df
    tune_train = sample(tune_train, TUNE_FRACTION)
    final_train = sample(train_all, FINAL_TRAIN_FRACTION)
    print(
        f"   tuning: {len(tune_train)} treino / {len(tune_val)} validação "
        f"({tune_info['val_start_date']}..{tune_info['val_end_date']}) | "
        f"final: {len(final_train)} treino / {len(test_df)} teste "
        f"({split_info['val_start_date']}..{split_info['val_end_date']})"
    )

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)
    rows = []
    with mlflow.start_run(run_name="imbalance_and_tuning"):
        mlflow.log_params(
            {
                "models": model_names,
                "tune_cutoff": TUNE_CUTOFF,
                "split_cutoff": SPLIT_DATE,
                "tune_fraction": TUNE_FRACTION,
                "final_train_fraction": FINAL_TRAIN_FRACTION,
                "n_tune_train": len(tune_train),
                "n_tune_val": len(tune_val),
                "n_final_train": len(final_train),
                "n_test": len(test_df),
                "selection_metric": "val_f1_macro",
            }
        )
        mlflow.log_metrics(
            {
                **class_shares(train_all["DELAY_CLASS"], "train"),
                **class_shares(test_df["DELAY_CLASS"], "test"),
            }
        )

        for name in model_names:
            base = get_model_params(config, name)
            best = None
            for trial, params in enumerate(get_tuning_trials(config, name)):
                label = overrides(base, params)
                print(f"2. {name} trial {trial} ({label})...")
                with mlflow.start_run(run_name=f"{name}_trial_{trial}", nested=True):
                    mlflow.log_params(
                        {
                            **params,
                            "model_name": name,
                            "trial": trial,
                            "stage": "tuning",
                        }
                    )
                    mlflow.set_tag("overrides", label)
                    result = fit_and_evaluate(name, params, tune_train, tune_val, "val")
                rows.append(
                    {"model": name, "stage": "val", "trial": trial, "overrides": label}
                    | result
                )
                if best is None or result["f1_macro"] > best[2]["f1_macro"]:
                    best = (trial, params, result)

            trial, params, _ = best
            label = overrides(base, params)
            print(f"3. {name}: melhor trial {trial} ({label}) -> avaliação no teste...")
            with mlflow.start_run(run_name=f"{name}_best_on_test", nested=True):
                mlflow.log_params(
                    {**params, "model_name": name, "trial": trial, "stage": "final"}
                )
                mlflow.set_tag("overrides", label)
                result = fit_and_evaluate(name, params, final_train, test_df, "test")
            rows.append(
                {"model": name, "stage": "test", "trial": trial, "overrides": label}
                | result
            )

        table = pd.DataFrame(rows)
        mlflow.log_text(table.to_csv(index=False), "tuning/results.csv")

    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
