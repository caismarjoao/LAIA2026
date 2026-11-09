"""Load a concrete MLflow Registry version at application startup.

Keep MLflow imported inside the function so API tests can run without
connecting to the Registry or installing MLflow in the test environment.
"""

import os


def load_registered_model():
    import mlflow.sklearn
    from mlflow import MlflowClient

    name = os.getenv("MODEL_NAME", "flight-delay-classifier")
    alias = os.getenv("MODEL_ALIAS", "champion")
    info = MlflowClient().get_model_version_by_alias(name=name, alias=alias)
    version = str(info.version)
    model = mlflow.sklearn.load_model(f"models:/{name}/{version}")
    return model, {"name": name, "alias": alias, "version": version}
