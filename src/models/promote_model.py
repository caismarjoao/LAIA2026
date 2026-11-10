"""Associar alias champion a uma versao do Model Registry.

Uso manual: python -m src.models.promote_model <versao>
O train_model usa promote_if_better para promover automaticamente.
"""

import os
import sys

from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

DEFAULT_MODEL_NAME = "flight-delay-classifier"
CHAMPION_ALIAS = "champion"


def model_name():
    """Nome do modelo no Registry; o mesmo env var e usado pela API (model_loader)."""
    return os.getenv("MODEL_NAME", DEFAULT_MODEL_NAME)


def promote(name, version, client=None):
    """Passa o alias champion para esta versao (falha se a versao nao existir)."""
    client = client or MlflowClient()
    client.get_model_version(name=name, version=version)
    client.set_registered_model_alias(name=name, alias=CHAMPION_ALIAS, version=version)
    print(f"Promovido: {name} versao {version} -> alias {CHAMPION_ALIAS}")


def champion_score(name, metric, client=None):
    """Valor da metrica no run do champion atual, ou None se ainda nao houver champion."""
    client = client or MlflowClient()
    try:
        champion = client.get_model_version_by_alias(name, CHAMPION_ALIAS)
    except MlflowException:
        return None
    return client.get_run(champion.run_id).data.metrics.get(metric)


def promote_if_better(name, version, score, metric, client=None):
    """Promove a versao se o score for melhor que o do champion atual. Devolve True se promoveu."""
    client = client or MlflowClient()
    atual = champion_score(name, metric, client)
    if atual is not None and score <= atual:
        print(
            f"Champion mantido: {metric} {score:.4f} nao supera o atual ({atual:.4f})"
        )
        return False
    promote(name, version, client)
    return True


def main():
    if len(sys.argv) != 2 or not sys.argv[1].isdigit():
        raise SystemExit("Uso: python -m src.models.promote_model <versao>")
    promote(model_name(), sys.argv[1])


if __name__ == "__main__":
    main()
