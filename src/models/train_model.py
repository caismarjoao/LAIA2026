"""Treino multi-modelo com registo no MLflow (Issue #59).

Uma execução treina todos os modelos configurados em configs/models.yaml com
o mesmo split, a mesma amostra de treino e a mesma seed. Cada modelo fica num
run MLflow próprio (nested), dentro de um run pai que guarda os parâmetros
comuns e a tabela de comparação (comparison/models.csv).

Os modelos treinados ficam guardados apenas no MLflow (artifacts de cada run).
O melhor modelo (SELECTION_METRIC; em empate técnico, até SELECTION_TOLERANCE,
ganha o mais leve) é registado no Model Registry e promovido a champion se
superar o atual; a API carrega o champion.

Uso: python -m src.models.train_model
  TRAIN_FRACTION=0.2  SPLIT_DATE=2023-07-01  COMPARE_RANDOM_SPLIT=false
  SELECTION_TOLERANCE=0.005
"""

import json
import os
import tempfile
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
from src.models.tracking import (
    feature_spec,
    lineage_tags,
    log_config_files,
    log_confusion_matrix_image,
    log_data_profile,
    log_datasets,
    log_subgroup_metrics,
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

MLFLOW_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")
MLFLOW_EXPERIMENT = os.environ.get("MLFLOW_EXPERIMENT_NAME") or "flight_delay_training"
MLFLOW_REGISTERED_MODEL = model_name()

SRC_DIR = Path(__file__).resolve().parents[1]

# Features de entrada por tipo de encoding (registadas em features/feature_spec.json)
FEATURE_GROUPS = {
    "input_features": input_features,
    "numeric_features": numeric_features,
    "low_card_categorical": low_card_categorical,
    "high_card_categorical": high_card_categorical,
}

SELECTION_METRIC = "test_f1_macro"
# Diferenças de macro-F1 até este valor contam como empate técnico e ganha o
# modelo mais leve. No #64, RF 0.390 (178 MB) vs HGB 0.385 (16 MB) está dentro
# do ruído entre treinos repetidos; um ganho tão pequeno não justifica 11x o tamanho.
SELECTION_TOLERANCE = float(os.environ.get("SELECTION_TOLERANCE", "0.005"))
SELECTION_TIE_BREAKER = "model_size_mb"

# Colunas mostradas primeiro na tabela de comparação; as restantes métricas vêm a seguir.
COMPARISON_COLUMNS = [
    "model",
    SELECTION_METRIC,
    "test_accuracy",
    "test_balanced_accuracy",
    "test_f1_weighted",
    "train_time_seconds",
    "model_size_mb",
    "run_id",
]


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
    # Prefixo no nome só fora do teste (ex.: val no tuning), para não colidirem
    image_name = (
        "confusion_matrix" if prefix == "test" else f"{prefix}_confusion_matrix"
    )
    log_confusion_matrix_image(y_test, y_pred, labels, f"evaluation/{image_name}.png")
    mlflow.log_dict(report, "evaluation/classification_report.json")
    mlflow.log_text(
        classification_report(y_test, y_pred, zero_division=0, digits=4),
        "evaluation/classification_report.txt",
    )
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


def serialized_size_mb(pipeline) -> float:
    """Tamanho do pipeline serializado com joblib, em MB."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "model.joblib"
        joblib.dump(pipeline, path)
        return path.stat().st_size / 1024**2


def train_and_log_model(
    name, params, X_train, y_train, X_test, y_test, shared_params, lineage
):
    """Treina um modelo num run MLflow nested e devolve a sua linha da comparação.

    `lineage` = {"tags": ..., "data_path": ...}: commit e versão dos dados, repetidos
    em cada run para que qualquer modelo seja rastreável sem passar pelo run pai.
    """
    pipeline = build_pipeline(name, params)
    classifier = pipeline.named_steps["classifier"]

    with mlflow.start_run(run_name=name, nested=True) as run:
        mlflow.set_tags({"model_name": name, **lineage["tags"]})
        log_datasets(
            {"training": X_train, "testing": X_test},
            lineage["data_path"],
            lineage["tags"]["data_md5"],
        )
        log_data_profile(y_train, y_test)
        log_config_files()
        mlflow.log_params(
            {
                **classifier.get_params(),
                "model_name": name,
                "model_type": type(classifier).__name__,
                **shared_params,
            }
        )

        inicio_treino = time.perf_counter()
        pipeline.fit(X_train, y_train)
        train_time = time.perf_counter() - inicio_treino

        y_pred = pipeline.predict(X_test)
        metrics = log_evaluation(y_test, y_pred)
        log_subgroup_metrics(X_test, y_test, y_pred, unique_labels(y_test, y_pred))
        mlflow.log_dict(
            feature_spec(pipeline, FEATURE_GROUPS), "features/feature_spec.json"
        )
        size_mb = serialized_size_mb(pipeline)
        mlflow.log_metrics({"train_time_seconds": train_time, "model_size_mb": size_mb})

        input_example = X_test.head(5)
        model_info = mlflow.sklearn.log_model(
            sk_model=pipeline,
            name="model",
            signature=infer_signature(input_example, pipeline.predict(input_example)),
            input_example=input_example,
            code_paths=[str(SRC_DIR)],
            skops_trusted_types=SKOPS_TRUSTED_TYPES,
        )

    print(
        f"   -> {name}: {SELECTION_METRIC}={metrics[SELECTION_METRIC]:.4f} | "
        f"accuracy={metrics['test_accuracy']:.4f} | "
        f"treino {train_time:.1f}s | {size_mb:.1f} MB"
    )
    return {
        "model": name,
        "run_id": run.info.run_id,
        "model_uri": model_info.model_uri,
        "train_time_seconds": train_time,
        "model_size_mb": size_mb,
        **metrics,
    }


def select_best(rows: list[dict], tolerance: float | None = None) -> dict:
    """Modelo com melhor SELECTION_METRIC; entre os que ficam a `tolerance` ou menos
    do melhor (empate técnico), escolhe o mais leve (SELECTION_TIE_BREAKER)."""
    tolerance = SELECTION_TOLERANCE if tolerance is None else tolerance
    top = max(row[SELECTION_METRIC] for row in rows)
    # A margem de 1e-9 evita que 0.390 - 0.385 (= 0.005000000000000004) fique fora.
    tied = [row for row in rows if top - row[SELECTION_METRIC] <= tolerance + 1e-9]
    return min(
        tied, key=lambda row: (row[SELECTION_TIE_BREAKER], -row[SELECTION_METRIC])
    )


def comparison_table(rows: list[dict]) -> pd.DataFrame:
    table = pd.DataFrame(rows).sort_values(SELECTION_METRIC, ascending=False)
    first = [c for c in COMPARISON_COLUMNS if c in table.columns]
    return table[first + [c for c in table.columns if c not in first]]


def main():
    project_root = Path.cwd()
    data_path = project_root / "data" / "processed" / "bts.parquet"

    # Treina sempre todos os modelos configurados; a escolha do melhor é feita no fim.
    models_config = load_models_config()
    model_names = list(models_config["models"])
    print(f"Modelos a treinar: {', '.join(model_names)}")

    print(f"0. A ligar ao MLflow em {MLFLOW_TRACKING_URI}...")
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT)

    print("1. A carregar os dados pré-processados...")
    df = load_dataset(data_path)

    # 2. Divisão Temporal por Data Explícita (Issue #50) — feita uma vez, igual para todos os modelos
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

    # Parâmetros comuns, registados no run pai e em cada run de modelo para
    # se poder confirmar no MLflow que todos usaram os mesmos dados.
    shared_params = {
        "data_path": str(data_path.relative_to(project_root)),
        "random_state": RANDOM_STATE,
        "train_fraction": TRAIN_FRACTION,
        "n_train_before_sampling": total_treino,
        "n_train": len(X_train),
        "n_val": len(X_test),
        **datas_split,
        **FEATURE_GROUPS,
    }

    # Commit do código e versão (MD5) dos dados, em todos os runs (Issue #62)
    lineage = {"tags": lineage_tags(data_path), "data_path": data_path}
    print(
        f"   -> Commit {lineage['tags']['git_commit'][:12]} | "
        f"dados {lineage['tags']['data_version']}"
    )

    split_label = (
        "random_split_comparison" if COMPARE_RANDOM_SPLIT else "temporal_split"
    )

    with mlflow.start_run(run_name=f"multi_model_{split_label}") as parent_run:
        mlflow.set_tags(lineage["tags"])
        log_datasets(
            {"training": X_train, "testing": X_test},
            data_path,
            lineage["tags"]["data_md5"],
        )
        log_data_profile(y_train, y_test)
        log_config_files()
        mlflow.log_params(
            {
                **shared_params,
                "models": model_names,
                "selection_metric": SELECTION_METRIC,
                "selection_tolerance": SELECTION_TOLERANCE,
                "selection_tie_breaker": SELECTION_TIE_BREAKER,
            }
        )

        # 3-4. Um run nested por modelo, todos com os mesmos X_train/X_test
        print(f"3. A treinar {len(model_names)} modelo(s) (configs/models.yaml)...")
        rows = [
            train_and_log_model(
                name,
                get_model_params(models_config, name),
                X_train,
                y_train,
                X_test,
                y_test,
                shared_params,
                lineage,
            )
            for name in model_names
        ]
        top_row = max(rows, key=lambda row: row[SELECTION_METRIC])
        best_row = select_best(rows)
        tie_break = best_row["run_id"] != top_row["run_id"]

        print("4. A registar a tabela de comparação no run pai...")
        table = comparison_table(rows)
        table.insert(1, "selected", table["run_id"] == best_row["run_id"])
        mlflow.log_text(table.to_csv(index=False), "comparison/models.csv")
        mlflow.set_tags(
            {
                "best_model": best_row["model"],
                "best_run_id": best_row["run_id"],
                "top_metric_model": top_row["model"],
                "selection_tie_break_applied": str(tie_break).lower(),
            }
        )
        mlflow.log_metric(f"best_{SELECTION_METRIC}", best_row[SELECTION_METRIC])

        print(f"\n--- Comparação ({datas_split['split_strategy']}) ---")
        with pd.option_context("display.width", 200, "display.max_columns", None):
            print(
                table[[c for c in COMPARISON_COLUMNS if c in table]]
                .round(4)
                .to_string(index=False)
            )
        print(
            f"\nMelhor modelo: {best_row['model']} ({SELECTION_METRIC}={best_row[SELECTION_METRIC]:.4f})"
        )
        if tie_break:
            print(
                f"   (empate técnico com {top_row['model']}: "
                f"{top_row[SELECTION_METRIC]:.4f}, diferença <= {SELECTION_TOLERANCE}; "
                f"escolhido o mais leve, {best_row['model_size_mb']:.1f} MB "
                f"vs {top_row['model_size_mb']:.1f} MB)"
            )

        # Não promover nem sobrescrever o modelo oficial se for apenas o run de comparação aleatória
        if COMPARE_RANDOM_SPLIT:
            print("Run de comparação aleatória concluído e registado no MLflow.")
            return

        print(f"\n5. A registar '{best_row['model']}' no Model Registry...")
        model_version = mlflow.register_model(
            best_row["model_uri"], MLFLOW_REGISTERED_MODEL
        )

        print(f"6. A comparar com o champion atual ({SELECTION_METRIC})...")
        is_champion = promote_if_better(
            MLFLOW_REGISTERED_MODEL,
            model_version.version,
            best_row[SELECTION_METRIC],
            SELECTION_METRIC,
        )

        metrics_path = project_root / "outputs" / "metrics.json"
        print(f"7. A guardar as métricas em: {metrics_path}")
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        with open(metrics_path, "w") as f:
            json.dump(
                {
                    "parent_run_id": parent_run.info.run_id,
                    "run_id": best_row["run_id"],
                    "best_model": best_row["model"],
                    "model_version": model_version.version,
                    "test_macro_f1": best_row[SELECTION_METRIC],
                    "is_champion": is_champion,
                    "models": {
                        r["model"]: {
                            "run_id": r["run_id"],
                            "test_macro_f1": r[SELECTION_METRIC],
                        }
                        for r in rows
                    },
                },
                f,
                indent=2,
            )
    print("Sucesso! Treino multi-modelo concluído.")


if __name__ == "__main__":
    main()
