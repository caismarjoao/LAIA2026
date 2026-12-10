import json
import os
import time
from pathlib import Path

import joblib
import mlflow
import pandas as pd
import pyarrow.parquet as pq
from dotenv import load_dotenv
from mlflow.models import infer_signature
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.utils.multiclass import unique_labels

from src.data.clean_data import (
    high_card_categorical,
    input_features,
    low_card_categorical,
    numeric_features,
)
from src.models.model_factory import (
    SKOPS_TRUSTED_TYPES,
    build_pipeline,
    get_model_params,
    load_models_config,
)
from src.models.promote_model import model_name, promote_if_better
from src.models.split import (
    DEFAULT_SPLIT_DATE,
    random_split_comparison,
    temporal_date_split,
)

load_dotenv()

TRAIN_FRACTION = float(os.environ.get("TRAIN_FRACTION", "0.2"))
if not 0 < TRAIN_FRACTION <= 1:
    raise ValueError(
        f"TRAIN_FRACTION tem de estar entre 0 e 1, recebido {TRAIN_FRACTION}"
    )

SPLIT_DATE = os.environ.get("SPLIT_DATE", DEFAULT_SPLIT_DATE)
COMPARE_RANDOM_SPLIT = os.environ.get("COMPARE_RANDOM_SPLIT", "false").lower() == "true"
RANDOM_STATE = 42

MODELS_CONFIG = load_models_config()
# MODEL_NAME is already the Registry name (promote_model/model_loader), so the
# model type uses its own variable.
MODEL_TYPE = os.environ.get("MODEL_TYPE") or MODELS_CONFIG["default_model"]

MLFLOW_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")
MLFLOW_EXPERIMENT = (
    os.environ.get("MLFLOW_EXPERIMENT_NAME") or "flight_delay_class_rf_baseline"
)
MLFLOW_REGISTERED_MODEL = model_name()

SRC_DIR = Path(__file__).resolve().parents[1]

SELECTION_METRIC = "test_f1_macro"


def log_evaluation(y_test, y_pred, prefix="test"):
    """Regista no run ativo as métricas de validação/teste e os respetivos relatórios."""
    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    labels = unique_labels(y_test, y_pred)

    metrics = {
        f"{prefix}_accuracy": accuracy_score(y_test, y_pred),
        f"{prefix}_balanced_accuracy": balanced_accuracy_score(y_test, y_pred),
        f"{prefix}_precision_macro": report["macro avg"]["precision"],
        f"{prefix}_recall_macro": report["macro avg"]["recall"],
        f"{prefix}_f1_macro": report["macro avg"]["f1-score"],
        f"{prefix}_f1_weighted": report["weighted avg"]["f1-score"],
    }
    for label in labels:
        for metric in ("precision", "recall", "f1-score"):
            metrics[f"{prefix}_{metric.replace('-score', '')}_class_{label}"] = report[
                str(label)
            ][metric]
    mlflow.log_metrics(metrics)

    matrix = pd.DataFrame(
        confusion_matrix(y_test, y_pred, labels=labels),
        index=[f"true_{label}" for label in labels],
        columns=[f"pred_{label}" for label in labels],
    )
    mlflow.log_text(matrix.to_csv(), "evaluation/confusion_matrix.csv")
    mlflow.log_dict(report, "evaluation/classification_report.json")
    return metrics


def load_dataset(data_path: Path, extra_columns=()) -> pd.DataFrame:
    """Lê o Parquet pré-processado com as colunas de entrada do modelo e o alvo."""
    available_cols = set(pq.read_schema(data_path).names)
    base_non_date = [c for c in input_features if c != "FL_DATE"]

    if "FL_DATE" in available_cols:
        read_cols = list(
            dict.fromkeys(input_features + list(extra_columns) + ["DELAY_CLASS"])
        )
        df = pd.read_parquet(data_path, columns=read_cols)
        df["FL_DATE"] = pd.to_datetime(df["FL_DATE"]).dt.strftime("%Y-%m-%d")
    else:
        read_cols = list(
            dict.fromkeys(
                base_non_date
                + list(extra_columns)
                + ["YEAR", "MONTH", "DAY_OF_MONTH", "DELAY_CLASS"]
            )
        )
        df = pd.read_parquet(data_path, columns=read_cols)
        df["FL_DATE"] = pd.to_datetime(
            dict(year=df["YEAR"], month=df["MONTH"], day=df["DAY_OF_MONTH"])
        ).dt.strftime("%Y-%m-%d")

    return df.astype(
        {
            "CRS_DEP_TIME": "float32",
            "DISTANCE": "float32",
            "ORIGIN_AIRPORT_ID": "int32",
            "DEST_AIRPORT_ID": "int32",
            "OP_CARRIER_FL_NUM": "int32",
            "DELAY_CLASS": "int64",
        }
    )


def main():
    project_root = Path.cwd()
    data_path = project_root / "data" / "processed" / "bts.parquet"
    model_dir = project_root / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    print(f"0. A ligar ao MLflow em {MLFLOW_TRACKING_URI}...")
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT)

    print("1. A carregar os dados pré-processados...")
    df = load_dataset(data_path)

    # 2. Divisão Temporal por Data Explícita (Issue #50)
    if COMPARE_RANDOM_SPLIT:
        print("2. A executar Random Split (apenas para comparação no relatório)...")
        train_df, test_df, datas_split = random_split_comparison(
            df, test_size=0.25, random_state=RANDOM_STATE
        )
    else:
        print(f"2. A executar Split Temporal por data (corte em {SPLIT_DATE})...")
        train_df, test_df, datas_split = temporal_date_split(df, split_date=SPLIT_DATE)

    print(
        f"   -> Treino: {datas_split['train_start_date']} a {datas_split['train_end_date']}"
    )
    print(
        f"   -> Validação/Teste: {datas_split['val_start_date']} a {datas_split['val_end_date']}"
    )

    X_train = train_df[input_features]
    y_train = train_df["DELAY_CLASS"]
    X_test = test_df[input_features]
    y_test = test_df["DELAY_CLASS"]

    # Amostra aleatória apenas dentro do conjunto de treino (nunca toca na validação)
    total_treino = len(X_train)
    X_train = X_train.sample(frac=TRAIN_FRACTION, random_state=RANDOM_STATE)
    y_train = y_train.loc[X_train.index]

    del df, train_df, test_df
    print(
        f"   -> Treino: {len(X_train)} voos ({TRAIN_FRACTION:.0%} de {total_treino}) | Validação: {len(X_test)} voos"
    )

    # 3. Pipeline Final (fit executado APENAS em X_train)
    print(f"3. A inicializar o modelo '{MODEL_TYPE}' (configs/models.yaml)...")
    model_params = get_model_params(MODELS_CONFIG, MODEL_TYPE)
    pipeline = build_pipeline(MODEL_TYPE, model_params)
    classifier = pipeline.named_steps["classifier"]

    split_label = (
        "random_split_comparison" if COMPARE_RANDOM_SPLIT else "temporal_split"
    )
    run_name = f"{MODEL_TYPE}_{split_label}"

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params(
            {
                **classifier.get_params(),
                "model_name": MODEL_TYPE,
                "model_type": type(classifier).__name__,
                "data_path": str(data_path.relative_to(project_root)),
                "train_fraction": TRAIN_FRACTION,
                "n_train_before_sampling": total_treino,
                "n_train": len(X_train),
                "n_val": len(X_test),
                **datas_split,
                "input_features": input_features,
                "numeric_features": numeric_features,
                "low_card_categorical": low_card_categorical,
                "high_card_categorical": high_card_categorical,
            }
        )

        print("4. A treinar o modelo (encoders/scalers ajustados apenas no treino)...")
        inicio_treino = time.perf_counter()
        pipeline.fit(X_train, y_train)
        mlflow.log_metric("train_time_seconds", time.perf_counter() - inicio_treino)

        print("5. A avaliar o modelo no conjunto de validação temporal...")
        y_pred = pipeline.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        print(f"\n--- Resultados ({datas_split['split_strategy']}) ---")
        print(f"Accuracy: {acc:.2%}")
        print("\nRelatório Detalhado:")
        print(classification_report(y_test, y_pred))
        metrics = log_evaluation(y_test, y_pred)

        # Não promover nem sobrescrever o modelo oficial se for apenas o run de comparação aleatória
        if COMPARE_RANDOM_SPLIT:
            print("Run de comparação aleatória concluído e registado no MLflow.")
            return

        model_path = model_dir / "baseline_model.pkl"
        print(f"\n6. A guardar o modelo final em: {model_path}")
        joblib.dump(pipeline, model_path)

        print("7. A registar o modelo no MLflow...")
        input_example = X_test.head(5)
        model_info = mlflow.sklearn.log_model(
            sk_model=pipeline,
            name="model",
            signature=infer_signature(input_example, pipeline.predict(input_example)),
            input_example=input_example,
            code_paths=[str(SRC_DIR)],
            skops_trusted_types=SKOPS_TRUSTED_TYPES,
            registered_model_name=MLFLOW_REGISTERED_MODEL,
        )

        print(f"8. A comparar com o champion atual ({SELECTION_METRIC})...")
        is_champion = promote_if_better(
            MLFLOW_REGISTERED_MODEL,
            model_info.registered_model_version,
            metrics[SELECTION_METRIC],
            SELECTION_METRIC,
        )

        metrics_path = project_root / "outputs" / "metrics.json"
        print(f"9. A guardar as métricas em: {metrics_path}")
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        with open(metrics_path, "w") as f:
            json.dump(
                {
                    "run_id": run.info.run_id,
                    "model_version": model_info.registered_model_version,
                    "test_macro_f1": metrics["test_f1_macro"],
                    "is_champion": is_champion,
                },
                f,
                indent=2,
            )
    print("Sucesso! Pipeline temporal concluído.")


if __name__ == "__main__":
    main()
