import json
import os
import time
import pandas as pd
from pathlib import Path
import joblib
import mlflow
from dotenv import load_dotenv
from mlflow.models import infer_signature
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    classification_report,
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
)
from sklearn.utils.multiclass import unique_labels

# Importar o teu preprocessor brilhante do Issue #4
from src.data.clean_data import (
    preprocessor,
    numeric_features,
    low_card_categorical,
    high_card_categorical,
)
from src.models.promote_model import model_name, promote_if_better

# Configuração vem de variáveis de ambiente (.env ou docker-compose), com estes valores por defeito.
# Sem .env, o MLflow usado é o servidor local: python src/tracking/start_mlflow.py
load_dotenv()

# Percentagem do conjunto de treino usada para treinar o modelo (o teste fica sempre completo)
TRAIN_FRACTION = float(os.environ.get("TRAIN_FRACTION", "0.2"))
if not 0 < TRAIN_FRACTION <= 1:
    raise ValueError(
        f"TRAIN_FRACTION tem de estar entre 0 e 1, recebido {TRAIN_FRACTION}"
    )
TEST_SIZE = 0.2
RANDOM_STATE = 42

MLFLOW_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")
# Um experiment por tipo de modelo; MLFLOW_EXPERIMENT_NAME é a variável que o próprio MLflow usa.
# O "or" cobre o caso de vir vazia do docker-compose
MLFLOW_EXPERIMENT = (
    os.environ.get("MLFLOW_EXPERIMENT_NAME") or "flight_delay_class_rf_baseline"
)
# Mesmo nome que a API procura (MODEL_NAME no docker-compose)
MLFLOW_REGISTERED_MODEL = model_name()

# A pasta src vai junto com o modelo, porque o pipeline depende do converter_para_texto
SRC_DIR = Path(__file__).resolve().parents[1]

# Tipos do pipeline que o formato skops (usado pelo MLflow) rejeita se não forem declarados
SKOPS_TRUSTED_TYPES = [
    "numpy.dtype",
    "sklearn.tree._tree.Tree",
    "src.data.clean_data.converter_para_texto",
]

# Temporário: sem conjunto de validação, o champion é escolhido pelo teste
SELECTION_METRIC = "test_f1_macro"


def data_do_voo(voo):
    """Devolve a data de um voo no formato dia/mês/ano."""
    return f"{int(voo['DAY_OF_MONTH'])}/{int(voo['MONTH'])}/{int(voo['YEAR'])}"


def log_evaluation(y_test, y_pred):
    """Regista no run ativo as métricas de teste, globais e por classe, e os respetivos relatórios."""
    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    labels = unique_labels(y_test, y_pred)

    metrics = {
        "test_accuracy": accuracy_score(y_test, y_pred),
        "test_balanced_accuracy": balanced_accuracy_score(y_test, y_pred),
        "test_precision_macro": report["macro avg"]["precision"],
        "test_recall_macro": report["macro avg"]["recall"],
        "test_f1_macro": report["macro avg"]["f1-score"],
        "test_f1_weighted": report["weighted avg"]["f1-score"],
    }
    for label in labels:
        for metric in ("precision", "recall", "f1-score"):
            metrics[f"test_{metric.replace('-score', '')}_class_{label}"] = report[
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


def main():
    project_root = Path.cwd()
    data_path = project_root / "data" / "processed" / "bts.parquet"
    model_dir = project_root / "models"

    # Criar pasta models se não existir
    model_dir.mkdir(parents=True, exist_ok=True)

    # Feito antes de carregar os dados para falhar logo se o servidor estiver desligado
    print(f"0. A ligar ao MLflow em {MLFLOW_TRACKING_URI}...")
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT)

    print("1. A carregar os dados pré-processados...")
    # Ler só as colunas usadas e reduzir os tipos antes de ordenar (o sort cria uma cópia)
    features = numeric_features + low_card_categorical + high_card_categorical
    df = pd.read_parquet(data_path, columns=features + ["DELAY_CLASS"])
    # Os IDs têm de ser inteiros: o converter_para_texto transformaria float em "10135.0"
    df = df.astype(
        {
            **{col: "float32" for col in numeric_features},
            "ORIGIN_AIRPORT_ID": "int32",
            "DEST_AIRPORT_ID": "int32",
            "DELAY_CLASS": "int8",
        }
    )

    # 2. Garantir que a ordem é cronológica para o Split Temporal
    print("2. A ordenar dados temporalmente...")
    df = df.sort_values(by=["YEAR", "MONTH", "DAY_OF_MONTH", "CRS_DEP_TIME"])

    # Definir X e y (Usando a coluna 'DELAY_CLASS' criada na fase de engenharia de features)
    X = df[features]
    y = df["DELAY_CLASS"]

    # 3. Train/Test Split (Temporal)
    # shuffle=False garante que o Teste são os voos mais recentes no tempo
    print("3. A dividir os dados em Treino e Teste (80/20)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, shuffle=False
    )
    # Os dados estão ordenados e a amostra de treino só é feita a seguir, por isso estes são os limites reais
    datas_split = {
        "train_start_date": data_do_voo(X_train.iloc[0]),
        "train_end_date": data_do_voo(X_train.iloc[-1]),
        "test_start_date": data_do_voo(X_test.iloc[0]),
        "test_end_date": data_do_voo(X_test.iloc[-1]),
    }
    print(
        f"   -> Treino: {datas_split['train_start_date']} a {datas_split['train_end_date']}"
    )
    print(
        f"   -> Teste: {datas_split['test_start_date']} a {datas_split['test_end_date']}"
    )

    # Amostra aleatória só depois do split: mantém todos os meses no treino e não toca no teste
    total_treino = len(X_train)
    X_train = X_train.sample(frac=TRAIN_FRACTION, random_state=RANDOM_STATE)
    y_train = y_train.loc[X_train.index]

    # Libertar memória antes do treino
    del df, X, y
    print(
        f"   -> Treino: {len(X_train)} voos ({TRAIN_FRACTION:.0%} de {total_treino}) | Teste: {len(X_test)} voos"
    )

    # 4. Criar o Pipeline Final (Preprocessor + Modelo)
    print("4. A inicializar o Random Forest Baseline...")
    rf_model = RandomForestClassifier(
        n_estimators=50,  # Leve e rápido
        max_depth=10,  # Evita overfitting
        random_state=RANDOM_STATE,
        n_jobs=-1,  # Usa todos os cores do teu processador
        class_weight="balanced",  # Lida com o desequilíbrio (mais voos a horas do que atrasados)
    )

    # Junta a limpeza de dados e o modelo matemático num único objeto!
    pipeline = Pipeline(
        steps=[("preprocessor", preprocessor), ("classifier", rf_model)]
    )

    with mlflow.start_run(run_name="random_forest_baseline") as run:
        mlflow.log_params(
            {
                **rf_model.get_params(),
                "model_type": type(rf_model).__name__,
                "data_path": str(data_path.relative_to(project_root)),
                "split_strategy": "temporal",
                "test_size": TEST_SIZE,
                "train_fraction": TRAIN_FRACTION,
                "n_train_before_sampling": total_treino,
                "n_train": len(X_train),
                "n_test": len(X_test),
                **datas_split,
                "numeric_features": numeric_features,
                "low_card_categorical": low_card_categorical,
                "high_card_categorical": high_card_categorical,
            }
        )

        # 5. Treinar o Modelo
        print("5. A treinar o modelo (isto pode demorar alguns minutos)...")
        inicio_treino = time.perf_counter()
        pipeline.fit(X_train, y_train)
        mlflow.log_metric("train_time_seconds", time.perf_counter() - inicio_treino)

        # 6. Avaliar o Modelo
        print("6. A avaliar o modelo nos dados de Teste (Futuro)...")
        y_pred = pipeline.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        print(f"\n--- Resultados do Baseline ---")
        print(f"Accuracy: {acc:.2%}")
        print("\nRelatório Detalhado:")
        print(classification_report(y_test, y_pred))
        metrics = log_evaluation(y_test, y_pred)

        # 7. Exportar o modelo para a API (Membro 4)
        model_path = model_dir / "baseline_model.pkl"
        print(f"\n7. A guardar o modelo final em: {model_path}")
        joblib.dump(pipeline, model_path)

        print("8. A registar o modelo no MLflow...")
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

        print(f"9. A comparar com o champion atual ({SELECTION_METRIC})...")
        is_champion = promote_if_better(
            MLFLOW_REGISTERED_MODEL,
            model_info.registered_model_version,
            metrics[SELECTION_METRIC],
            SELECTION_METRIC,
        )

        # Resumo do run para ser lido fora do MLflow (ex.: CI ou relatório)
        metrics_path = project_root / "outputs" / "metrics.json"
        print(f"10. A guardar as métricas em: {metrics_path}")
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
    print("Sucesso! O teu pipeline está pronto para Produção.")


if __name__ == "__main__":
    main()
