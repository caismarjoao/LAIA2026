"""Temporal vs random split: which estimate predicts future performance? (Issue #50)

Same model (default config) and same data window, three numbers:
  A. random-split estimate : random 75/25 split of FL_DATE < SPLIT_DATE
  B. temporal estimate     : train < TUNE_CUTOFF, evaluate TUNE_CUTOFF..SPLIT_DATE
  C. actual future         : train < SPLIT_DATE, evaluate FL_DATE >= SPLIT_DATE
A and B only use data available before SPLIT_DATE, so the one closer to C is
the more honest validation strategy.

Usage: python -m src.models.compare_splits   (TRAIN_FRACTION, MODEL_TYPE, TUNE_CUTOFF, SPLIT_DATE)
"""

import os
from pathlib import Path

import mlflow
import pandas as pd

from src.models.model_factory import get_model_params, load_models_config
from src.models.split import (
    DEFAULT_SPLIT_DATE,
    random_split_comparison,
    temporal_date_split,
)
from src.models.train_model import MLFLOW_TRACKING_URI, RANDOM_STATE, load_dataset
from src.models.tune_models import fit_and_evaluate, sample

TUNE_CUTOFF = os.environ.get("TUNE_CUTOFF", "2023-04-01")
SPLIT_DATE = os.environ.get("SPLIT_DATE", DEFAULT_SPLIT_DATE)
TRAIN_FRACTION = float(os.environ.get("TRAIN_FRACTION", "0.2"))
EXPERIMENT = os.environ.get("MLFLOW_SPLIT_EXPERIMENT", "flight_delay_split_comparison")


def main():
    config = load_models_config()
    model = os.environ.get("MODEL_TYPE") or config["default_model"]
    params = get_model_params(config, model)

    df = load_dataset(Path.cwd() / "data" / "processed" / "bts.parquet")
    past, future, _ = temporal_date_split(df, split_date=SPLIT_DATE)
    del df

    rand_train, rand_eval, _ = random_split_comparison(
        past, test_size=0.25, random_state=RANDOM_STATE
    )
    temp_train, temp_eval, _ = temporal_date_split(past, split_date=TUNE_CUTOFF)
    scenarios = {
        "A_random_split_estimate": (rand_train, rand_eval),
        "B_temporal_split_estimate": (temp_train, temp_eval),
        "C_actual_future": (past, future),
    }

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)
    rows = []
    with mlflow.start_run(run_name=f"split_comparison_{model}"):
        mlflow.log_params(
            {
                "model_name": model,
                "tune_cutoff": TUNE_CUTOFF,
                "split_cutoff": SPLIT_DATE,
                "train_fraction": TRAIN_FRACTION,
            }
        )
        for scenario, (train_df, eval_df) in scenarios.items():
            print(f"-> {scenario}...")
            train_df = sample(train_df, TRAIN_FRACTION)
            with mlflow.start_run(run_name=scenario, nested=True):
                mlflow.log_params(
                    {
                        **params,
                        "scenario": scenario,
                        "n_train": len(train_df),
                        "n_eval": len(eval_df),
                        "train_dates": f"{train_df['FL_DATE'].min()}..{train_df['FL_DATE'].max()}",
                        "eval_dates": f"{eval_df['FL_DATE'].min()}..{eval_df['FL_DATE'].max()}",
                    }
                )
                result = fit_and_evaluate(model, params, train_df, eval_df, "eval")
            rows.append({"scenario": scenario} | result)

        table = pd.DataFrame(rows)
        actual = table.loc[table["scenario"] == "C_actual_future", "f1_macro"].item()
        table["gap_vs_actual_f1_macro"] = table["f1_macro"] - actual
        for row in table.itertuples():
            mlflow.log_metric(f"{row.scenario}_f1_macro", row.f1_macro)
        mlflow.log_text(table.to_csv(index=False), "split_comparison.csv")

    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
