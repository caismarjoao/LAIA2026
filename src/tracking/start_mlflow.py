import subprocess
from pathlib import Path


def start_mlflow():
    # src/tracking/start_mlflow.py
    # sobe 3 níveis até à raiz do projeto
    project_root = Path(__file__).resolve().parents[2]

    mlruns_dir = project_root / "mlruns"
    artifacts_dir = mlruns_dir / "artifacts"
    db_path = mlruns_dir / "mlflow.db"

    artifacts_dir.mkdir(parents=True, exist_ok=True)

    command = [
        "mlflow",
        "server",
        "--backend-store-uri",
        f"sqlite:///{db_path}",
        "--default-artifact-root",
        str(artifacts_dir),
        "--host",
        # Local development server, reachable from the docker compose containers.
        "0.0.0.0",  # nosec B104
        "--port",
        "5000",
    ]

    subprocess.run(command)


if __name__ == "__main__":
    start_mlflow()
