#!/usr/bin/env bash
# Verifica servicos, volume e endpoints depois de fazer train + promote + inference.
set -euo pipefail
cd "$(dirname "$0")/.."
echo '[1/5] Estado dos containers:'
docker compose ps
echo '[2/5] Volume MLflow:'
docker volume inspect flight-delay-mlops_mlflow_data --format '{{ .Name }} -> {{ .Mountpoint }}'
echo '[3/5] MLflow HTTP:'
curl --fail --silent --show-error --output /dev/null http://127.0.0.1:5000/
echo 'MLflow responde na porta 5000.'
echo '[4/5] Inference /health:'
curl --fail --silent --show-error http://127.0.0.1:8000/health
echo
echo '[5/5] Inference /features:'
curl --fail --silent --show-error http://127.0.0.1:8000/features
echo
echo 'Verificacoes HTTP/volume concluidas. Para testar previsoes:'
echo 'docker compose run --rm training python -m scripts.smoke_test'
