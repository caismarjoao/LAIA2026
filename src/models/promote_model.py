"""Associar alias champion a uma versao APROVADA do Model Registry."""

import os
import sys

from mlflow import MlflowClient


def main():
    if len(sys.argv) != 2 or not sys.argv[1].isdigit():
        raise SystemExit("Uso: python -m src.models.promote_model <versao>")
    name = os.getenv("MODEL_NAME", "flight-delay-classifier")
    version = sys.argv[1]
    client = MlflowClient()
    # Forca erro se nao existir esta versao.
    client.get_model_version(name=name, version=version)
    client.set_registered_model_alias(name=name, alias="champion", version=version)
    print(f"Promovido: {name} versao {version} -> alias champion")


if __name__ == "__main__":
    main()
