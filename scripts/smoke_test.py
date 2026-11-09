"""Teste end-to-end dentro do container training.

Ex.: docker compose run --rm training python -m scripts.smoke_test
"""
import json
import os
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pyarrow.parquet as pq

BASE_URL = os.getenv("INFERENCE_URL", "http://inference:8000").rstrip("/")
DATASET = Path("/app/data/processed/bts.parquet")


def get_json(path):
    with urlopen(f"{BASE_URL}{path}", timeout=20) as response:
        return json.load(response)


def main():
    print(f"A testar API em: {BASE_URL}")
    health = get_json("/health")
    assert health["status"] == "ok", health
    print("/health:", health)

    features = get_json("/features")["required_features"]
    print("/features:", features)
    parquet_file = pq.ParquetFile(DATASET)
    first_batch = next(parquet_file.iter_batches(batch_size=2, columns=features))
    # to_json() evita problemas com int64/float32 ao converter para JSON.
    flight_records = json.loads(first_batch.to_pandas().to_json(orient="records"))
    payload = json.dumps({"flights": flight_records}).encode("utf-8")
    request = Request(
        f"{BASE_URL}/classify", data=payload,
        headers={"Content-Type": "application/json"}, method="POST",
    )
    with urlopen(request, timeout=60) as response:
        result = json.load(response)
    preds = result["predictions"]
    assert len(preds) == len(flight_records), result
    for prediction in preds:
        assert abs(sum(prediction["probabilities"].values()) - 1) < 1e-6
        assert str(prediction["predicted_delay_class"]) in prediction["probabilities"]
    print("/classify:", json.dumps(result, indent=2, ensure_ascii=False))

    # Invalid input should be rejected BEFORE calling the model.
    invalid_flight = {**flight_records[0], "MONTH": 13}
    invalid_payload = json.dumps({"flights": [invalid_flight]}).encode("utf-8")
    invalid_request = Request(
        f"{BASE_URL}/classify", data=invalid_payload,
        headers={"Content-Type": "application/json"}, method="POST",
    )
    try:
        with urlopen(invalid_request, timeout=20):
            raise AssertionError("Invalid input incorrectly accepted by /classify")
    except HTTPError as exc:
        assert exc.code == 422, f"Expected 422, received {exc.code}"
    print("/classify invalid input: HTTP 422 (OK)")

    print("OK - teste end-to-end concluido!")


if __name__ == "__main__":
    main()
