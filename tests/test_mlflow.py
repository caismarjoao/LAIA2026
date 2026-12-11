import urllib.request
import uuid

import mlflow
import pytest
from mlflow.tracking import MlflowClient

# mlflow server must be running before executing this test.
# You can start it by running the following command in a separate terminal:
# python src/tracking/start_mlflow.py


def servidor_ligado():
    try:
        urllib.request.urlopen("http://localhost:5000/health", timeout=2)
        return True
    except OSError:
        return False


@pytest.mark.skipif(not servidor_ligado(), reason="Servidor MLflow desligado")
def test_mlflow_server_logging():

    mlflow.set_tracking_uri("http://localhost:5000")

    client = MlflowClient()

    experiment_name = f"test_{uuid.uuid4()}"

    experiment_id = mlflow.create_experiment(experiment_name)

    try:
        mlflow.set_experiment(experiment_name)

        with mlflow.start_run():

            mlflow.log_param("test", "connection")

            mlflow.log_metric("accuracy", 1.0)

        runs = client.search_runs(experiment_ids=[experiment_id])

        assert len(runs) == 1

    finally:
        client.delete_experiment(experiment_id)
