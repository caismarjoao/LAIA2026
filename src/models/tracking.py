"""Registo complementar no MLflow (Issue #62): rastreabilidade de código, dados,
features, configuração e avaliação de cada modelo.

Cada função escreve no run MLflow ativo; o train_model chama-as no run pai e em
cada run nested, para que a partir de qualquer modelo se saiba que código, dados,
features e configuração o produziram e como se portou (global e por subgrupo).
"""

import hashlib
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # sem display: o treino corre em Docker/CI

import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import pandas as pd  # noqa: E402
from mlflow.utils.git_utils import get_git_commit  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    accuracy_score,
    f1_score,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Significado de DELAY_CLASS (configs/datasets/bts_flights_config.yaml, target.classes)
CLASS_NAMES = {0: "on_time", 1: "moderate_delay", 2: "severe_delay"}

# Ficheiros de configuração que definem o treino; ficam como artefactos de cada run.
CONFIG_FILES = [
    PROJECT_ROOT / "configs" / "models.yaml",
    PROJECT_ROOT / "configs" / "datasets" / "bts_flights_config.yaml",
]

# Subgrupos com métricas próprias: coluna de entrada -> nome do artefacto
SUBGROUP_COLUMNS = {
    "OP_UNIQUE_CARRIER": "carrier",
    "ORIGIN_AIRPORT_ID": "origin",
}


# --- Código e dados -------------------------------------------------------------


def git_commit() -> str:
    """Commit do código: GITHUB_SHA (CI/Docker, sem .git) ou o repositório local."""
    for var in ("GITHUB_SHA", "GIT_COMMIT"):
        if os.environ.get(var):
            return os.environ[var]
    return get_git_commit(str(PROJECT_ROOT)) or "unknown"


def file_md5(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """MD5 do ficheiro de dados: identifica a versão exata usada no treino.

    O projeto não usa DVC; este hash tem o mesmo papel (é também o que o DVC
    guardaria num ficheiro .dvc para o mesmo ficheiro).
    """
    digest = hashlib.md5(usedforsecurity=False)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def lineage_tags(data_path: Path) -> dict:
    """Tags que ligam o run ao commit do código e à versão dos dados."""
    data_md5 = file_md5(data_path)
    return {
        "git_commit": git_commit(),
        "data_md5": data_md5,
        "data_version": data_md5[:12],
        "data_file_mb": f"{data_path.stat().st_size / 1024**2:.1f}",
    }


def log_datasets(datasets: dict, source: Path, digest: str) -> None:
    """Liga os conjuntos de treino/teste ao run (secção "Datasets" do MLflow).

    `datasets` = {"training": df, "testing": df}. O digest é o MD5 do ficheiro de
    origem, para que o MLflow mostre a mesma versão que a tag data_version.
    """
    for context, df in datasets.items():
        dataset = mlflow.data.from_pandas(
            df,
            source=str(source),
            name=f"bts_{context}",
            targets="DELAY_CLASS" if "DELAY_CLASS" in df else None,
            digest=digest[:12],
        )
        mlflow.log_input(dataset, context=context)


def class_distribution(y: pd.Series, prefix: str) -> dict:
    """Contagem e proporção de cada classe, como métricas MLflow."""
    counts = y.value_counts().sort_index()
    metrics = {f"{prefix}_rows": float(len(y))}
    for label, count in counts.items():
        metrics[f"{prefix}_class_count_{int(label)}"] = float(count)
        metrics[f"{prefix}_class_share_{int(label)}"] = float(count / len(y))
    return metrics


def log_data_profile(y_train: pd.Series, y_test: pd.Series) -> None:
    """Tamanhos dos conjuntos e distribuição das classes no treino e no teste."""
    mlflow.log_metrics(
        {**class_distribution(y_train, "train"), **class_distribution(y_test, "test")}
    )


def log_config_files(files=CONFIG_FILES) -> None:
    for path in files:
        mlflow.log_artifact(str(path), artifact_path="config")


# --- Features ------------------------------------------------------------------


def preprocessed_feature_names(pipeline) -> list[str]:
    """Nomes das colunas que saem do preprocessor (as que o classificador recebe).

    O pipeline inteiro não expõe get_feature_names_out (os FunctionTransformer não o
    implementam); os passos intermédios mantêm as colunas, por isso basta perguntar
    ao último passo de cada transformer (scaler, one-hot, target encoder).
    """
    preprocessor = pipeline.named_steps["preprocessor"]
    names = []
    for name, transformer, columns in preprocessor.transformers_:
        if name == "remainder" or transformer == "drop":
            continue
        last = (
            transformer.steps[-1][1] if hasattr(transformer, "steps") else transformer
        )
        names += [f"{name}__{c}" for c in last.get_feature_names_out(list(columns))]
    return names


def feature_spec(pipeline, feature_groups: dict) -> dict:
    """Features de entrada, grupos por tipo de encoding e features finais do modelo."""
    final = preprocessed_feature_names(pipeline)
    return {
        **feature_groups,
        "n_preprocessed_features": len(final),
        "preprocessed_features": final,
    }


# --- Avaliação -----------------------------------------------------------------


def confusion_matrix_figure(y_true, y_pred, labels):
    """Matriz de confusão em contagens e normalizada por classe real (recall)."""
    names = [CLASS_NAMES.get(int(label), str(label)) for label in labels]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, normalize, title, fmt in (
        (axes[0], None, "Contagens", "d"),
        (axes[1], "true", "Normalizada por classe real", ".2f"),
    ):
        ConfusionMatrixDisplay.from_predictions(
            y_true,
            y_pred,
            labels=labels,
            display_labels=names,
            normalize=normalize,
            values_format=fmt,
            cmap="Blues",
            colorbar=False,
            ax=ax,
        )
        ax.set_title(title)
        ax.tick_params(axis="x", labelrotation=20)
    fig.tight_layout()
    return fig


def log_confusion_matrix_image(
    y_true, y_pred, labels, artifact_file="evaluation/confusion_matrix.png"
) -> None:
    fig = confusion_matrix_figure(y_true, y_pred, labels)
    try:
        mlflow.log_figure(fig, artifact_file)
    finally:
        plt.close(fig)


def subgroup_metrics(groups: pd.Series, y_true, y_pred, labels) -> pd.DataFrame:
    """Métricas por valor de `groups` (ex.: por companhia), do maior grupo para o menor.

    O macro-F1 usa sempre todas as classes (`labels`), para os grupos serem
    comparáveis entre si e com o valor global.
    """
    frame = pd.DataFrame(
        {
            "group": groups.to_numpy(),
            "y_true": pd.Series(y_true).to_numpy(),
            "y_pred": pd.Series(y_pred).to_numpy(),
        }
    )
    rows = []
    for value, part in frame.groupby("group", sort=False):
        row = {
            groups.name: value,
            "n_flights": len(part),
            "share_of_test": len(part) / len(frame),
            "accuracy": accuracy_score(part["y_true"], part["y_pred"]),
            "f1_macro": f1_score(
                part["y_true"],
                part["y_pred"],
                labels=labels,
                average="macro",
                zero_division=0,
            ),
        }
        for label in labels:
            row[f"true_share_{int(label)}"] = (part["y_true"] == label).mean()
            row[f"pred_share_{int(label)}"] = (part["y_pred"] == label).mean()
        rows.append(row)
    return (
        pd.DataFrame(rows)
        .sort_values(["n_flights", groups.name], ascending=[False, True])
        .reset_index(drop=True)
    )


def log_subgroup_metrics(X_test: pd.DataFrame, y_true, y_pred, labels) -> None:
    """Um CSV por subgrupo (companhia, aeroporto de origem) em evaluation/."""
    for column, label in SUBGROUP_COLUMNS.items():
        if column not in X_test:
            continue
        table = subgroup_metrics(X_test[column], y_true, y_pred, labels)
        mlflow.log_text(table.to_csv(index=False), f"evaluation/metrics_by_{label}.csv")
