"""Treino temporal Random Forest + registo do pipeline no MLflow."""

import os
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.data.clean_data import (
    preprocessor,
    numeric_features,
    low_card_categorical,
    high_card_categorical,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "bts.parquet"
MODEL_NAME = os.getenv("MODEL_NAME", "flight-delay-classifier")
TRAIN_FRACTION = float(os.getenv("TRAIN_FRACTION", "0.2"))


def main():
    if not 0 < TRAIN_FRACTION <= 1:
        raise ValueError("TRAIN_FRACTION tem de estar em (0, 1].")
    if not DATA_PATH.is_file():
        raise FileNotFoundError(
            f"Dataset nao encontrado: {DATA_PATH}. "
            "Usa o teu bts.parquet ou gera um dataset demo."
        )
    features = list(
        dict.fromkeys(numeric_features + low_card_categorical + high_card_categorical)
    )
    if not all(
        col in features for col in ["YEAR", "MONTH", "DAY_OF_MONTH", "CRS_DEP_TIME"]
    ):
        raise ValueError("As features de ordenacao temporal estao em falta.")

    print("1. A carregar bts.parquet...", flush=True)
    df = pd.read_parquet(DATA_PATH, columns=features + ["DELAY_CLASS"])
    # Os aeroportos foram guardados como inteiros no teu treino original.
    dtypes = {col: "float32" for col in numeric_features}
    dtypes.update(
        {
            "ORIGIN_AIRPORT_ID": "int32",
            "DEST_AIRPORT_ID": "int32",
            "DELAY_CLASS": "int8",
        }
    )
    df = df.astype(dtypes)

    print("2. A ordenar cronologicamente e separar 80/20...", flush=True)
    df = df.sort_values(["YEAR", "MONTH", "DAY_OF_MONTH", "CRS_DEP_TIME"])
    X, y = df[features], df["DELAY_CLASS"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )
    if y_train.nunique() < 2:
        raise ValueError("O conjunto de treino tem apenas uma classe.")
    total_train = len(X_train)
    first_test = X_test.iloc[0]
    # Amostra APENAS treino, preservando integralmente o teste temporal.
    X_train = X_train.sample(frac=TRAIN_FRACTION, random_state=42)
    y_train = y_train.loc[X_train.index]
    del df, X, y

    print(
        f"   Treino: {len(X_train)} de {total_train}; Teste: {len(X_test)}", flush=True
    )
    classifier = RandomForestClassifier(
        n_estimators=50,
        max_depth=10,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced",
    )
    pipeline = Pipeline(
        [
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )

    mlflow.set_experiment("flight-delay-baseline")
    with mlflow.start_run(run_name="random-forest-baseline"):
        mlflow.log_params(
            {
                "train_fraction": TRAIN_FRACTION,
                "test_fraction": 0.2,
                "train_rows": len(X_train),
                "test_rows": len(X_test),
                "n_estimators": 50,
                "max_depth": 10,
                "class_weight": "balanced",
                "random_state": 42,
                "first_test_date": (
                    f"{int(first_test['YEAR']):04d}-"
                    f"{int(first_test['MONTH']):02d}-"
                    f"{int(first_test['DAY_OF_MONTH']):02d}"
                ),
            }
        )

        print("3. A treinar...", flush=True)
        pipeline.fit(X_train, y_train)
        print("4. A avaliar...", flush=True)
        y_pred = pipeline.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        f1_macro = f1_score(y_test, y_pred, average="macro", zero_division=0)
        mlflow.log_metrics({"test_accuracy": accuracy, "test_f1_macro": f1_macro})
        report = classification_report(y_test, y_pred, zero_division=0)
        mlflow.log_text(report, "classification_report.txt")
        print(f"Accuracy: {accuracy:.2%}, F1 macro: {f1_macro:.4f}", flush=True)
        print(report, flush=True)

        print("5. A registar o pipeline completo no MLflow...", flush=True)
        example = X_train.head(3).copy()
        signature = infer_signature(example, pipeline.predict(example))
        info = mlflow.sklearn.log_model(
            sk_model=pipeline,
            name="pipeline",
            registered_model_name=MODEL_NAME,
            signature=signature,
            input_example=example,
            code_paths=["src"],
            serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
        )
        print(f"Modelo registado: {MODEL_NAME}", flush=True)
        print(f"Model URI: {info.model_uri}", flush=True)
        print(
            "Consulta Models na interface MLflow e promove a versao validada para champion.",
            flush=True,
        )


if __name__ == "__main__":
    main()
