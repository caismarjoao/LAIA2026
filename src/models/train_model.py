"""Treino multi-modelo com registo no MLflow (Issues #59 e #65).

Uma execução treina os modelos configurados em configs/models.yaml (todos, ou só
os de TRAIN_MODELS) com o mesmo split, a mesma amostra de treino e a mesma seed.
Cada modelo fica num run MLflow próprio (nested, stage=selection), dentro de um
run pai que guarda os parâmetros comuns e a tabela de comparação
(comparison/models.csv).

O melhor modelo (SELECTION_METRIC; em empate técnico, até SELECTION_TOLERANCE,
ganha o mais leve) é retreinado com os mesmos hiperparâmetros em todos os dados
(treino + teste, amostra REFIT_FRACTION) num run nested próprio (stage=refit).
É esse modelo retreinado que é registado no Model Registry, com as métricas de
teste do run de seleção em tags da versão. Cada versão nova recebe o alias
staging; passa a champion se superar o atual. A API carrega o champion.

A promoção a champion (o stage "Production") passa por um quality gate (Issue #70,
src/models/promotion.py): o candidato e o champion atual são avaliados no mesmo
teste e o candidato só é promovido se ganhar macro-F1 suficiente sem degradar
nenhum subgrupo importante. A decisão e os motivos ficam em promotion/ no run pai
e em tags da versão; o champion substituído fica arquivado.

Cada treino regista também o baseline trivial "sempre on_time" (Issue #95), no
mesmo teste e com as mesmas métricas: um run nested (stage=baseline) que entra na
tabela de comparação como referência, mas nunca é escolhido nem registado.

Uso: python -m src.models.train_model
  TRAIN_FRACTION=0.2  REFIT_FRACTION=1.0  TRAIN_MODELS=  (vazio = todos)
  SPLIT_DATE=2023-07-01  COMPARE_RANDOM_SPLIT=false  SELECTION_TOLERANCE=0.005
"""

import gc
import json
import os
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from dotenv import load_dotenv
from mlflow import MlflowClient
from mlflow.models import infer_signature
from sklearn.dummy import DummyClassifier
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
from src.data.origin_delay_features import (
    ORIGIN_DELAY_FEATURES,
    ORIGIN_DEPARTURE_FEATURES,
)
from src.data.previous_leg_features import PREVIOUS_LEG_NUMERIC, PREVIOUS_LEG_STATUS
from src.inference.lookup import FEATURE_DTYPES
from src.models.model_factory import (
    SKOPS_TRUSTED_TYPES,
    build_pipeline,
    get_model_params,
    load_models_config,
)
from src.models.promote_model import (
    archive,
    champion_score,
    get_champion,
    model_name,
    promote,
    set_staging,
)
from src.models.promotion import evaluate_champion
from src.models.split import (
    DEFAULT_SPLIT_DATE,
    random_split_comparison,
    temporal_date_split_sampled,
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


def fraction_from_env(name: str, default: str) -> float:
    value = float(os.environ.get(name) or default)  # vazio = valor por omissão
    if not 0 < value <= 1:
        raise ValueError(f"{name} tem de estar entre 0 e 1, recebido {value}")
    return value


# Amostra do período de treino usada para comparar os modelos.
TRAIN_FRACTION = fraction_from_env("TRAIN_FRACTION", "0.2")
# Amostra de todos os dados (treino + teste) usada para retreinar o vencedor.
REFIT_FRACTION = fraction_from_env("REFIT_FRACTION", "1.0")
# Modelos a comparar, separados por vírgulas; vazio = todos os de configs/models.yaml.
TRAIN_MODELS = [
    m.strip() for m in os.environ.get("TRAIN_MODELS", "").split(",") if m.strip()
]

SPLIT_DATE = os.environ.get("SPLIT_DATE", DEFAULT_SPLIT_DATE)
COMPARE_RANDOM_SPLIT = os.environ.get("COMPARE_RANDOM_SPLIT", "false").lower() == "true"
RANDOM_STATE = 42
# Primeiro dia do período de avaliação (#68): load_dataset recusa voos a partir dele.
EVALUATION_START = "2024-01-01"

MLFLOW_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")
# Experiment por conjunto de features: os modelos só com as features do pedido
# ficam em flight_delay_training (histórico); com as features de outros voos, em
# flight_delay_training_lookup. MLFLOW_EXPERIMENT_NAME, se definido, manda.
MLFLOW_EXPERIMENT = os.environ.get("MLFLOW_EXPERIMENT_NAME") or None
REQUEST_ONLY_EXPERIMENT = "flight_delay_training"
LOOKUP_EXPERIMENT = "flight_delay_training_lookup"

# Cor fixa por modelo no MLflow UI (a UI lê a tag mlflow.runColor; sem ela a cor
# vem do ID do run). O refit usa a cor do modelo de onde vem.
RUN_COLOR_TAG = "mlflow.runColor"
PARENT_RUN_COLOR = "#7C3AED"
MLFLOW_REGISTERED_MODEL = model_name()

SRC_DIR = Path(__file__).resolve().parents[1]

# Features de outros voos (#54, #55): calculadas no pré-processamento e, na API,
# pelo lookup store com as mesmas funções (#61, #67). Só usam resultados
# conhecidos antes de CRS_DEP_TIME - prediction.lead_minutes.
OTHER_FLIGHT_GROUPS = {
    "previous_leg": {
        "numeric": PREVIOUS_LEG_NUMERIC,
        "low_card": [PREVIOUS_LEG_STATUS],
    },
    "origin_delays": {"numeric": ORIGIN_DELAY_FEATURES, "low_card": []},
    "origin_departures": {"numeric": ORIGIN_DEPARTURE_FEATURES, "low_card": []},
}
# Grupos usados pelo modelo, separados por vírgulas; "none" = só as features do
# pedido (o contrato antigo, sem lookup). Por omissão, todos.
TRAIN_FEATURE_GROUPS = [
    g.strip()
    for g in (os.environ.get("TRAIN_FEATURE_GROUPS") or ",".join(OTHER_FLIGHT_GROUPS))
    .replace("none", "")
    .split(",")
    if g.strip()
]

SELECTION_METRIC = "test_f1_macro"
# Diferenças de macro-F1 até este valor contam como empate técnico e ganha o
# modelo mais leve. No #64, RF 0.390 (178 MB) vs HGB 0.385 (16 MB) está dentro
# do ruído entre treinos repetidos; um ganho tão pequeno não justifica 11x o tamanho.
SELECTION_TOLERANCE = float(os.environ.get("SELECTION_TOLERANCE", "0.005"))
SELECTION_TIE_BREAKER = "model_size_mb"

# Baseline trivial (Issue #95): prever sempre on_time (DELAY_CLASS 0, a classe
# maioritária). Dá ~70% de accuracy mas macro-F1 ~0.29, a referência mínima.
BASELINE_NAME = "baseline_always_on_time"
RUN_COLORS = {
    "hist_gradient_boosting": "#2563EB",
    "random_forest": "#16A34A",
    "logistic_regression": "#EA580C",
    BASELINE_NAME: "#6B7280",
}
BASELINE_CLASS = 0

# Métricas do run de seleção copiadas para as tags da versão registada: o modelo
# retreinado já viu o período de teste, por isso não tem métricas de teste próprias.
VERSION_METRIC_TAGS = [
    SELECTION_METRIC,
    "test_accuracy",
    "test_balanced_accuracy",
    "test_f1_weighted",
]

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


def experiment_name(groups=None) -> str:
    """Experiment do treino: MLFLOW_EXPERIMENT_NAME, ou um por conjunto de features."""
    if MLFLOW_EXPERIMENT:
        return MLFLOW_EXPERIMENT
    groups = TRAIN_FEATURE_GROUPS if groups is None else groups
    return LOOKUP_EXPERIMENT if groups else REQUEST_ONLY_EXPERIMENT


def run_color(model: str) -> dict:
    """Tag de cor do run para este modelo (vazia se o modelo não tiver cor fixa)."""
    color = RUN_COLORS.get(model)
    return {RUN_COLOR_TAG: color} if color else {}


def model_features(groups: list[str]) -> dict:
    """Colunas de entrada do modelo: as do pedido mais as dos grupos de outros voos.

    Devolve {"columns", "extra_numeric", "extra_low_card", "groups"}: o que o
    build_pipeline recebe e o que é registado em features/feature_spec.json.
    """
    unknown = sorted(set(groups) - set(OTHER_FLIGHT_GROUPS))
    if unknown:
        raise ValueError(
            f"TRAIN_FEATURE_GROUPS desconhecidos: {unknown}. "
            f"Disponíveis: {sorted(OTHER_FLIGHT_GROUPS)} ou 'none'"
        )
    extra_numeric = [c for g in groups for c in OTHER_FLIGHT_GROUPS[g]["numeric"]]
    extra_low_card = [c for g in groups for c in OTHER_FLIGHT_GROUPS[g]["low_card"]]
    return {
        "columns": input_features + extra_numeric + extra_low_card,
        "extra_numeric": extra_numeric,
        "extra_low_card": extra_low_card,
        "groups": list(groups),
    }


def feature_groups(features: dict) -> dict:
    """Features de entrada por tipo de encoding (features/feature_spec.json e params)."""
    return {
        "input_features": features["columns"],
        "numeric_features": numeric_features + features["extra_numeric"],
        "low_card_categorical": low_card_categorical + features["extra_low_card"],
        "high_card_categorical": high_card_categorical,
        "other_flight_groups": features["groups"],
    }


def pipeline_for(name: str, params: dict, features: dict):
    return build_pipeline(
        name,
        params,
        extra_numeric=features["extra_numeric"],
        extra_low_card=features["extra_low_card"],
    )


def iso_dates(values: pd.Series, format=None) -> np.ndarray:
    """Datas como texto YYYY-MM-DD, convertendo cada data diferente uma só vez.

    Há ~730 datas para 13M voos: converter voo a voo cria 13M textos (~0,9 GB
    em pandas 2) e é lento; assim, os voos do mesmo dia partilham o mesmo texto.
    Valores em falta ficam NaN, como com pd.to_datetime(...).dt.strftime.
    """
    codes, uniques = pd.factorize(values)
    parsed = pd.to_datetime(
        pd.Series(uniques.astype(str) if format else uniques), format=format
    )
    formatted = parsed.dt.strftime("%Y-%m-%d").to_numpy(dtype=object)
    return np.append(formatted, np.nan)[codes]  # código -1 (em falta) -> NaN


def load_dataset(data_path: Path, extra_columns=()) -> pd.DataFrame:
    """Lê o Parquet pré-processado com as colunas de entrada do modelo e o alvo."""
    available_cols = set(pq.read_schema(data_path).names)
    base_non_date = [c for c in input_features if c != "FL_DATE"]

    if "FL_DATE" in available_cols:
        read_cols = list(
            dict.fromkeys(input_features + list(extra_columns) + ["DELAY_CLASS"])
        )
        df = pd.read_parquet(data_path, columns=read_cols)
        df["FL_DATE"] = iso_dates(df["FL_DATE"])
    else:
        read_cols = list(
            dict.fromkeys(
                base_non_date
                + list(extra_columns)
                + ["YEAR", "MONTH", "DAY_OF_MONTH", "DELAY_CLASS"]
            )
        )
        df = pd.read_parquet(data_path, columns=read_cols)
        df["FL_DATE"] = iso_dates(
            df["YEAR"] * 10000 + df["MONTH"] * 100 + df["DAY_OF_MONTH"],
            format="%Y%m%d",
        )

    # #68: o período de avaliação (leaderboard) nunca entra no treino.
    if (df["FL_DATE"] >= EVALUATION_START).any():
        raise ValueError(
            f"{data_path} tem voos com FL_DATE >= {EVALUATION_START} "
            "(período de avaliação): o treino só pode usar dados anteriores"
        )

    # Features de outros voos com os mesmos tipos que a API lhes dá (lookup.py)
    extra_dtypes = {c: FEATURE_DTYPES[c] for c in extra_columns if c in FEATURE_DTYPES}
    return df.astype(
        {
            "CRS_DEP_TIME": "float32",
            "DISTANCE": "float32",
            "ORIGIN_AIRPORT_ID": "int32",
            "DEST_AIRPORT_ID": "int32",
            "OP_CARRIER_FL_NUM": "int32",
            "DELAY_CLASS": "int64",
            **extra_dtypes,
        }
    )


def serialized_size_mb(pipeline) -> float:
    """Tamanho do pipeline serializado com joblib, em MB."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "model.joblib"
        joblib.dump(pipeline, path)
        return path.stat().st_size / 1024**2


def log_pipeline(pipeline, input_example):
    """Guarda o pipeline no run ativo, com assinatura, exemplo de input e o código de src/."""
    return mlflow.sklearn.log_model(
        sk_model=pipeline,
        name="model",
        signature=infer_signature(input_example, pipeline.predict(input_example)),
        input_example=input_example,
        code_paths=[str(SRC_DIR)],
        skops_trusted_types=SKOPS_TRUSTED_TYPES,
    )


def train_and_log_model(
    name, params, X_train, y_train, X_test, y_test, shared_params, lineage, features
):
    """Treina um modelo num run MLflow nested e devolve a sua linha da comparação.

    `lineage` = {"tags": ..., "data_path": ...}: commit e versão dos dados, repetidos
    em cada run para que qualquer modelo seja rastreável sem passar pelo run pai.
    """
    pipeline = pipeline_for(name, params, features)
    classifier = pipeline.named_steps["classifier"]

    with mlflow.start_run(run_name=name, nested=True) as run:
        mlflow.set_tags(
            {
                "model_name": name,
                "stage": "selection",
                **run_color(name),
                **lineage["tags"],
            }
        )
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
            feature_spec(pipeline, feature_groups(features)),
            "features/feature_spec.json",
        )
        size_mb = serialized_size_mb(pipeline)
        mlflow.log_metrics({"train_time_seconds": train_time, "model_size_mb": size_mb})
        model_info = log_pipeline(pipeline, X_test.head(5))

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
        # Predições no teste, para o quality gate (#70); retiradas antes da tabela
        "y_pred": y_pred,
    }


def evaluate_baseline(X_train, y_train, X_test, y_test, shared_params, lineage):
    """Avalia o baseline "sempre on_time" no mesmo teste, num run nested stage=baseline.

    Não é um candidato: fica fora do select_best e nunca é registado.
    Devolve a sua linha da comparação (model, run_id e métricas de teste).
    """
    baseline = DummyClassifier(strategy="constant", constant=BASELINE_CLASS)
    with mlflow.start_run(run_name=BASELINE_NAME, nested=True) as run:
        mlflow.set_tags(
            {
                "model_name": BASELINE_NAME,
                "stage": "baseline",
                **run_color(BASELINE_NAME),
                **lineage["tags"],
            }
        )
        log_data_profile(y_train, y_test)
        mlflow.log_params(
            {
                "model_name": BASELINE_NAME,
                "model_type": "DummyClassifier",
                "strategy": "constant",
                "constant": BASELINE_CLASS,
                **shared_params,
            }
        )
        baseline.fit(X_train, y_train)
        y_pred = baseline.predict(X_test)
        metrics = log_evaluation(y_test, y_pred)
        log_subgroup_metrics(X_test, y_test, y_pred, unique_labels(y_test, y_pred))

    print(
        f"   -> {BASELINE_NAME}: {SELECTION_METRIC}={metrics[SELECTION_METRIC]:.4f} | "
        f"accuracy={metrics['test_accuracy']:.4f} (referência, não é candidato)"
    )
    return {"model": BASELINE_NAME, "run_id": run.info.run_id, **metrics}


def refit_and_log_model(
    best_row, params, X_all, y_all, refit_params, lineage, features
):
    """Retreina o modelo vencedor (mesmos hiperparâmetros) em todos os dados, num run
    nested com stage=refit. Não há métricas de teste: este modelo já viu o teste.

    Devolve {"run_id", "model_uri", "train_time_seconds", "model_size_mb"}.
    """
    name = best_row["model"]
    pipeline = pipeline_for(name, params, features)
    classifier = pipeline.named_steps["classifier"]

    with mlflow.start_run(run_name=f"refit_{name}", nested=True) as run:
        mlflow.set_tags(
            {
                "model_name": name,
                "stage": "refit",
                "selection_run_id": best_row["run_id"],
                **run_color(name),
                **lineage["tags"],
            }
        )
        log_datasets(
            {"training": X_all}, lineage["data_path"], lineage["tags"]["data_md5"]
        )
        log_config_files()
        mlflow.log_params(
            {
                **classifier.get_params(),
                "model_name": name,
                "model_type": type(classifier).__name__,
                **refit_params,
            }
        )

        inicio_treino = time.perf_counter()
        pipeline.fit(X_all, y_all)
        train_time = time.perf_counter() - inicio_treino

        mlflow.log_dict(
            feature_spec(pipeline, feature_groups(features)),
            "features/feature_spec.json",
        )
        size_mb = serialized_size_mb(pipeline)
        mlflow.log_metrics({"train_time_seconds": train_time, "model_size_mb": size_mb})
        model_info = log_pipeline(pipeline, X_all.head(5))

    print(
        f"   -> refit {name}: {len(X_all)} voos | treino {train_time:.1f}s | {size_mb:.1f} MB"
    )
    return {
        "run_id": run.info.run_id,
        "model_uri": model_info.model_uri,
        "train_time_seconds": train_time,
        "model_size_mb": size_mb,
    }


# Parâmetros do retreino quando o candidato é rejeitado e o retreino é saltado
SKIPPED_REFIT = {
    "skipped": True,
    "refit_fraction": 0.0,
    "n_refit": 0,
    "refit_start_date": "",
    "refit_end_date": "",
}


def version_tags(
    best_row, refit, refit_params, parent_run_id, lineage, baseline_row
) -> dict:
    """Tags da versão registada: de onde vem, com que código/dados e quão boa é."""
    baseline_score = float(baseline_row[SELECTION_METRIC])
    skipped = refit_params.get("skipped", False)
    return {
        "model_name": best_row["model"],
        "selection_run_id": best_row["run_id"],
        "refit": "skipped_rejected" if skipped else "done",
        "refit_run_id": refit["run_id"] or "none",
        "parent_run_id": parent_run_id,
        "git_commit": lineage["tags"]["git_commit"],
        "data_version": lineage["tags"]["data_version"],
        "data_md5": lineage["tags"]["data_md5"],
        "train_fraction": str(TRAIN_FRACTION),
        "refit_fraction": str(refit_params["refit_fraction"]),
        "refit_n_rows": str(refit_params["n_refit"]),
        "refit_date_range": (
            "none"
            if skipped
            else f"{refit_params['refit_start_date']}..{refit_params['refit_end_date']}"
        ),
        "selection_metric": SELECTION_METRIC,
        **{metric: str(float(best_row[metric])) for metric in VERSION_METRIC_TAGS},
        f"baseline_{SELECTION_METRIC}": str(baseline_score),
        f"{SELECTION_METRIC}_vs_baseline": str(
            float(best_row[SELECTION_METRIC]) - baseline_score
        ),
        "baseline_run_id": baseline_row["run_id"],
    }


def load_refit_data(data_path: Path, project_root: Path, features: dict):
    """Dados do retreino (#65): todo o período (treino + teste), amostra REFIT_FRACTION.

    Lidos do disco só depois da seleção e do gate, quando os dados da seleção já
    foram libertados: assim o retreino com 100% (13M voos) tem a memória para si.
    Com 100% não há cópias: o alvo sai com pop e o resto já são as features.
    """
    columns = features["columns"]
    df = load_dataset(data_path, columns[len(input_features) :])
    n_total = len(df)
    if REFIT_FRACTION < 1:
        df = df.sample(frac=REFIT_FRACTION, random_state=RANDOM_STATE)
    refit_params = {
        "random_state": RANDOM_STATE,
        "refit_fraction": REFIT_FRACTION,
        "n_refit_before_sampling": n_total,
        "n_refit": len(df),
        "refit_start_date": df["FL_DATE"].min(),
        "refit_end_date": df["FL_DATE"].max(),
        "data_path": str(data_path.relative_to(project_root)),
    }
    y = df.pop("DELAY_CLASS")
    X = df if list(df.columns) == list(columns) else df[columns]
    return X, y, refit_params


def resolve_model_names(models_config: dict, requested: list[str]) -> list[str]:
    """Modelos a treinar: os pedidos em TRAIN_MODELS, ou todos se a lista estiver vazia."""
    configured = list(models_config["models"])
    if not requested:
        return configured
    unknown = sorted(set(requested) - set(configured))
    if unknown:
        raise ValueError(
            f"TRAIN_MODELS tem modelos que não estão em configs/models.yaml: {unknown}. "
            f"Disponíveis: {configured}"
        )
    return list(dict.fromkeys(requested))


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


def evaluate_promotion(best_row, candidate_pred, X_test, y_test):
    """Quality gate Staging -> champion (Issue #70), parte 1: decidir.

    Compara o modelo de seleção do candidato com o do champion atual no mesmo
    teste (src/models/promotion.py). Só precisa dos modelos de seleção, por isso
    corre ANTES do retreino: o teste e as predições podem depois ser libertados
    e o retreino tem a memória toda. Se o champion não conseguir prever estes
    dados (ex.: treinado com outras features), compara o test_f1_macro guardado
    e regista porquê. Não altera nada: devolve (decision, subgroups, champion).
    """
    client = MlflowClient()
    name = MLFLOW_REGISTERED_MODEL
    champion = get_champion(name, client)
    labels = unique_labels(y_test, candidate_pred)
    subgroups = None

    if champion is None:
        decision = {
            "promote": True,
            "method": "no_champion",
            "reasons": [
                "no current champion: the first registered version is promoted"
            ],
        }
    else:
        try:
            decision, subgroups = evaluate_champion(
                champion, X_test, y_test, candidate_pred, labels, client
            )
        except Exception as e:  # o champion não consegue prever estes dados
            stored = champion_score(name, SELECTION_METRIC, client)
            candidate = float(best_row[SELECTION_METRIC])
            decision = {
                "promote": stored is None or candidate > stored,
                "method": "stored_metric_fallback",
                "candidate_f1_macro": candidate,
                "champion_f1_macro": stored,
                "reasons": [
                    "champion could not be evaluated on the holdout "
                    f"({type(e).__name__}: {str(e)[:300]})",
                    f"compared stored {SELECTION_METRIC}: {candidate:.4f} vs {stored}",
                ],
            }
        decision["champion_version"] = str(champion.version)

    decision["decided_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    return decision, subgroups, champion


def apply_promotion(model_version, decision, subgroups, champion):
    """Quality gate, parte 2: aplicar a decisão à versão registada.

    Promove e arquiva o champion anterior (se for o caso) e regista a decisão em
    promotion/ no run pai e em tags da versão candidata.
    """
    client = MlflowClient()
    name = MLFLOW_REGISTERED_MODEL
    version = str(model_version.version)
    decision["candidate_version"] = version
    status = "promoted" if decision["promote"] else "rejected"

    if decision["promote"]:
        promote(name, version, client)
        if champion is not None:
            archive(name, champion.version, version, client)

    mlflow.log_dict(decision, "promotion/decision.json")
    if subgroups is not None:
        mlflow.log_text(subgroups.to_csv(index=False), "promotion/subgroups.csv")
    mlflow.set_tags(
        {"promotion_decision": status, "promotion_method": decision["method"]}
    )
    gate_metrics = {
        f"promotion_{key}": decision[key]
        for key in ("candidate_f1_macro", "champion_f1_macro", "gain")
        if isinstance(decision.get(key), float)
    }
    if decision.get("worst_subgroup"):
        gate_metrics["promotion_worst_subgroup_drop"] = decision["worst_subgroup"][
            "drop"
        ]
    if gate_metrics:
        mlflow.log_metrics(gate_metrics)

    version_tags = {
        "promotion_decision": status,
        "promotion_method": decision["method"],
        "promotion_reason": " | ".join(decision["reasons"])[:4900],
        "promotion_decided_at": decision["decided_at"],
    }
    if champion is not None:
        version_tags["promotion_vs_version"] = str(champion.version)
    if "gain" in decision:
        version_tags["promotion_gain"] = str(decision["gain"])
    for key, value in version_tags.items():
        client.set_model_version_tag(name, version, key, value)

    print(f"   -> {status.upper()} ({decision['method']})")
    for reason in decision["reasons"]:
        print(f"      - {reason}")
    return decision


def _fmt(value, digits=4) -> str:
    """Número para a tabela markdown; vazio para NaN (ex.: tamanho do baseline)."""
    if value is None or (isinstance(value, float) and value != value):
        return ""
    return f"{value:.{digits}f}" if isinstance(value, float) else str(value)


def training_summary_markdown(
    table: pd.DataFrame,
    datas_split: dict,
    lineage_tags: dict,
    model_version,
    refit_params: dict,
    decision: dict,
) -> str:
    """Resumo do treino em markdown, para o GITHUB_STEP_SUMMARY do workflow (#73)."""
    status = "PROMOVIDO a champion" if decision["promote"] else "REJEITADO"
    columns = [
        ("model", "Modelo", 0),
        ("selected", "Escolhido", 0),
        (SELECTION_METRIC, "macro-F1", 4),
        ("test_accuracy", "Accuracy", 4),
        ("test_balanced_accuracy", "Bal. accuracy", 4),
        ("train_time_seconds", "Treino (s)", 1),
        ("model_size_mb", "Tamanho (MB)", 1),
    ]
    lines = [
        "## Treino multi-modelo",
        "",
        f"- Commit `{lineage_tags['git_commit'][:12]}` · dados `{lineage_tags['data_version']}`",
        f"- Split {datas_split['split_strategy']}: treino {datas_split['train_start_date']} a "
        f"{datas_split['train_end_date']} (amostra {TRAIN_FRACTION:.0%}), teste "
        f"{datas_split['val_start_date']} a {datas_split['val_end_date']}",
        "",
        "### Comparação no teste",
        "",
        "| " + " | ".join(header for _, header, _ in columns) + " |",
        "|" + "|".join("---" for _ in columns) + "|",
    ]
    for _, row in table.iterrows():
        cells = []
        for key, _, digits in columns:
            value = row.get(key)
            if key == "selected":
                cells.append("✅" if bool(value) else "")
            elif digits:
                cells.append(_fmt(None if pd.isna(value) else float(value), digits))
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    lines += [
        "",
        "### Modelo registado",
        "",
        f"- `{MLFLOW_REGISTERED_MODEL}` versão **{model_version.version}** (alias `staging`)",
        (
            "- Retreino saltado (candidato rejeitado): registado o modelo de seleção"
            if refit_params.get("skipped")
            else f"- Retreinado com {refit_params['n_refit']} voos "
            f"({refit_params['refit_start_date']} a {refit_params['refit_end_date']}, "
            f"amostra {REFIT_FRACTION:.0%})"
        ),
        "",
        f"### Quality gate: {status}",
        "",
        f"- Método: `{decision['method']}`"
        + (
            f" · contra a versão {decision['champion_version']}"
            if decision.get("champion_version")
            else ""
        ),
    ]
    lines += [f"- {reason}" for reason in decision["reasons"]]
    return "\n".join(lines) + "\n"


def comparison_table(rows: list[dict]) -> pd.DataFrame:
    table = pd.DataFrame(rows).sort_values(SELECTION_METRIC, ascending=False)
    first = [c for c in COMPARISON_COLUMNS if c in table.columns]
    return table[first + [c for c in table.columns if c not in first]]


def main():
    project_root = Path.cwd()
    data_path = project_root / "data" / "processed" / "bts.parquet"

    # Treina todos os modelos configurados (ou só os de TRAIN_MODELS); a escolha do
    # melhor é feita no fim.
    models_config = load_models_config()
    model_names = resolve_model_names(models_config, TRAIN_MODELS)
    print(f"Modelos a treinar: {', '.join(model_names)}")
    features = model_features(TRAIN_FEATURE_GROUPS)
    print(
        f"Features: {len(features['columns'])} colunas "
        f"(outros voos: {', '.join(features['groups']) or 'nenhum'})"
    )

    print(f"0. A ligar ao MLflow em {MLFLOW_TRACKING_URI}...")
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    experiment = experiment_name(features["groups"])
    print(f"   -> Experiment: {experiment}")
    mlflow.set_experiment(experiment)

    print("1. A carregar os dados pré-processados...")
    df = load_dataset(data_path, features["columns"][len(input_features) :])

    # 2. Divisão Temporal por Data Explícita (Issue #50) — feita uma vez, igual para todos os modelos
    if COMPARE_RANDOM_SPLIT:
        print("2. A executar Random Split (apenas para comparação no relatório)...")
        train_df, test_df, datas_split = random_split_comparison(
            df, test_size=0.25, random_state=RANDOM_STATE
        )
        total_treino = len(train_df)
        # Amostra aleatória apenas dentro do conjunto de treino (nunca toca na validação)
        train_df = train_df.sample(frac=TRAIN_FRACTION, random_state=RANDOM_STATE)
    else:
        print(f"2. A executar Split Temporal por data (corte em {SPLIT_DATE})...")
        # Divide e tira a amostra do treino sem copiar a tabela inteira (memória da VM)
        train_df, test_df, datas_split, total_treino = temporal_date_split_sampled(
            df,
            split_date=SPLIT_DATE,
            train_fraction=TRAIN_FRACTION,
            random_state=RANDOM_STATE,
        )
    # Os dados do retreino só são lidos depois da seleção e do gate (load_refit_data)
    del df
    gc.collect()

    print(
        f"   -> Treino: {datas_split['train_start_date']} a {datas_split['train_end_date']}"
    )
    print(
        f"   -> Validação/Teste: {datas_split['val_start_date']} a {datas_split['val_end_date']}"
    )

    y_train = train_df.pop("DELAY_CLASS")
    y_test = test_df.pop("DELAY_CLASS")
    # Sem cópia quando as colunas já são as do modelo (o caso normal)
    columns = features["columns"]
    X_train = train_df if list(train_df.columns) == columns else train_df[columns]
    X_test = test_df if list(test_df.columns) == columns else test_df[columns]
    del train_df, test_df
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
        **feature_groups(features),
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
        mlflow.set_tags(
            {
                **lineage["tags"],
                RUN_COLOR_TAG: PARENT_RUN_COLOR,
                "feature_set": "+".join(["request", *features["groups"]]),
            }
        )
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
                features,
            )
            for name in model_names
        ]
        predictions = {row["run_id"]: row.pop("y_pred") for row in rows}
        baseline_row = evaluate_baseline(
            X_train, y_train, X_test, y_test, shared_params, lineage
        )
        top_row = max(rows, key=lambda row: row[SELECTION_METRIC])
        best_row = select_best(rows)
        tie_break = best_row["run_id"] != top_row["run_id"]

        print("4. A registar a tabela de comparação no run pai...")
        # O baseline entra na tabela como referência (selected=False)
        table = comparison_table(rows + [baseline_row])
        table.insert(1, "selected", table["run_id"] == best_row["run_id"])
        mlflow.log_text(table.to_csv(index=False), "comparison/models.csv")
        mlflow.set_tags(
            {
                "best_model": best_row["model"],
                "best_run_id": best_row["run_id"],
                "baseline_run_id": baseline_row["run_id"],
                "top_metric_model": top_row["model"],
                "selection_tie_break_applied": str(tie_break).lower(),
            }
        )
        mlflow.log_metrics(
            {
                f"best_{SELECTION_METRIC}": best_row[SELECTION_METRIC],
                f"baseline_{SELECTION_METRIC}": baseline_row[SELECTION_METRIC],
                f"best_{SELECTION_METRIC}_vs_baseline": (
                    best_row[SELECTION_METRIC] - baseline_row[SELECTION_METRIC]
                ),
            }
        )

        print(f"\n--- Comparação ({datas_split['split_strategy']}) ---")
        with pd.option_context("display.width", 200, "display.max_columns", None):
            print(
                table[[c for c in COMPARISON_COLUMNS if c in table]]
                .round(4)
                .to_string(index=False)
            )
        print(
            f"\nMelhor modelo: {best_row['model']} ({SELECTION_METRIC}={best_row[SELECTION_METRIC]:.4f}; "
            f"baseline sempre on_time {baseline_row[SELECTION_METRIC]:.4f})"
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

        # O gate só precisa dos modelos de seleção: decide-se já e aplica-se depois
        # do registo, para libertar o teste antes do retreino.
        print("5. Quality gate: candidato vs champion atual no mesmo teste...")
        decision, gate_subgroups, champion = evaluate_promotion(
            best_row, predictions[best_row["run_id"]], X_test, y_test
        )
        print(f"   -> {'PROMOVER' if decision['promote'] else 'REJEITAR'}")

        # Libertar tudo o que era da seleção: o retreino com 100% precisa da memória
        del X_train, y_train, X_test, y_test, predictions
        gc.collect()

        if decision["promote"]:
            X_refit, y_refit, refit_params = load_refit_data(
                data_path, project_root, features
            )
            print(
                f"\n6. A retreinar '{best_row['model']}' com todos os dados "
                f"({REFIT_FRACTION:.0%} de {refit_params['n_refit_before_sampling']} voos)..."
            )
            refit = refit_and_log_model(
                best_row,
                get_model_params(models_config, best_row["model"]),
                X_refit,
                y_refit,
                refit_params,
                lineage,
                features,
            )
            mlflow.set_tag("refit_run_id", refit["run_id"])
            del X_refit, y_refit
            gc.collect()
        else:
            # Rejeitado: o retreino não vai a champion, por isso não se gasta a
            # memória (o refit com 100% não cabe na VM ao lado dos serviços).
            # Regista-se o modelo de seleção, para a decisão ficar na versão.
            print(
                "\n6. Candidato rejeitado: retreino saltado; "
                "regista-se o modelo de seleção."
            )
            refit = {"run_id": None, "model_uri": best_row["model_uri"]}
            refit_params = SKIPPED_REFIT
            mlflow.set_tag("refit", "skipped_rejected")

        print("7. A registar o modelo retreinado no Model Registry...")
        model_version = mlflow.register_model(
            refit["model_uri"],
            MLFLOW_REGISTERED_MODEL,
            tags=version_tags(
                best_row,
                refit,
                refit_params,
                parent_run.info.run_id,
                lineage,
                baseline_row,
            ),
        )
        set_staging(MLFLOW_REGISTERED_MODEL, model_version.version)

        print("8. A aplicar a decisão do quality gate...")
        decision = apply_promotion(model_version, decision, gate_subgroups, champion)
        is_champion = decision["promote"]

        metrics_path = project_root / "outputs" / "metrics.json"
        print(f"9. A guardar as métricas em: {metrics_path}")
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        with open(metrics_path, "w") as f:
            json.dump(
                {
                    "parent_run_id": parent_run.info.run_id,
                    "selection_run_id": best_row["run_id"],
                    "refit_run_id": refit["run_id"],
                    "best_model": best_row["model"],
                    "model_version": model_version.version,
                    "test_macro_f1": best_row[SELECTION_METRIC],
                    "baseline_test_macro_f1": baseline_row[SELECTION_METRIC],
                    "git_commit": lineage["tags"]["git_commit"],
                    "is_champion": is_champion,
                    "promotion_method": decision["method"],
                    "promotion_reasons": decision["reasons"],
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
        summary_path = project_root / "outputs" / "summary.md"
        summary_path.write_text(
            training_summary_markdown(
                table,
                datas_split,
                lineage["tags"],
                model_version,
                refit_params,
                decision,
            ),
            encoding="utf-8",
        )
    print("Sucesso! Treino multi-modelo concluído.")


if __name__ == "__main__":
    main()
