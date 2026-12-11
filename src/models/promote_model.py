"""Aliases do Model Registry (Issues #65 e #70).

  staging  -> a ultima versao registada pelo treino (set_staging)
  champion -> a versao servida pela API (o stage "Production"); so muda se a nova
              passar o quality gate (src/models/promotion.py). A versao que perde
              o alias fica arquivada (tags archived, archived_at, replaced_by).

Uso manual (ex.: rollback): python -m src.models.promote_model <versao>
"""

import os
import sys
from datetime import datetime, timezone

from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

DEFAULT_MODEL_NAME = "flight-delay-classifier"
CHAMPION_ALIAS = "champion"
STAGING_ALIAS = "staging"


def model_name():
    """Nome do modelo no Registry; o mesmo env var e usado pela API (model_loader)."""
    return os.getenv("MODEL_NAME", DEFAULT_MODEL_NAME)


def promote(name, version, client=None):
    """Passa o alias champion para esta versao (falha se a versao nao existir)."""
    client = client or MlflowClient()
    client.get_model_version(name=name, version=version)
    client.set_registered_model_alias(name=name, alias=CHAMPION_ALIAS, version=version)
    print(f"Promovido: {name} versao {version} -> alias {CHAMPION_ALIAS}")


def set_staging(name, version, client=None):
    """Passa o alias staging para esta versao (a ultima treinada, melhor ou nao)."""
    client = client or MlflowClient()
    client.set_registered_model_alias(name=name, alias=STAGING_ALIAS, version=version)
    print(f"Alias {STAGING_ALIAS}: {name} versao {version}")


def get_champion(name, client=None):
    """Versao com o alias champion, ou None se ainda nao houver."""
    client = client or MlflowClient()
    try:
        return client.get_model_version_by_alias(name, CHAMPION_ALIAS)
    except MlflowException:
        return None


def archive(name, version, replaced_by, client=None):
    """Marca uma versao que deixou de ser champion como arquivada (fica para rollback)."""
    client = client or MlflowClient()
    tags = {
        "archived": "true",
        "archived_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "replaced_by": str(replaced_by),
    }
    for key, value in tags.items():
        client.set_model_version_tag(name, version, key, value)
    print(f"Arquivada: {name} versao {version} (substituida pela {replaced_by})")


def champion_score(name, metric, client=None):
    """Valor da metrica do champion atual, ou None se ainda nao houver champion.

    Le primeiro a tag da versao: as versoes retreinadas (#65) guardam la a metrica
    do run de selecao, porque o run de retreino nao tem metricas de teste. As
    versoes antigas, registadas a partir do proprio run de selecao, nao tem a tag
    e a metrica vem do run.
    """
    client = client or MlflowClient()
    try:
        champion = client.get_model_version_by_alias(name, CHAMPION_ALIAS)
    except MlflowException:
        return None
    if metric in (champion.tags or {}):
        return float(champion.tags[metric])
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
    promote_manually(model_name(), sys.argv[1])


def promote_manually(name, version, client=None):
    """Promocao manual (ex.: rollback): arquiva o champion anterior e
    desarquiva a versao escolhida, se estava arquivada."""
    client = client or MlflowClient()
    previous = get_champion(name, client)
    promote(name, version, client)
    client.set_model_version_tag(name, version, "archived", "false")
    client.set_model_version_tag(name, version, "promotion_decision", "manual")
    if previous is not None and str(previous.version) != str(version):
        archive(name, previous.version, version, client)


if __name__ == "__main__":
    main()
