"""End-to-end test of a RUNNING inference API (spec mlops_project_flight.v1.1).

Sends requests in the format the centralized evaluator uses (raw BTS records
with FL_DATE and extra columns) and checks the responses.
Only uses the Python standard library, so it runs anywhere:

  # Against the VM (VPN on):
  INFERENCE_URL=http://10.17.0.220:8080 python -m scripts.smoke_test
  # Inside docker compose:
  docker compose run --rm training python -m scripts.smoke_test

Exits with code 1 on the first failed check.
"""

import json
import os
import sys
from urllib.error import HTTPError
from urllib.request import Request, urlopen

BASE_URL = os.getenv("INFERENCE_URL", "http://inference:8000").rstrip("/")
VALID_CATEGORIES = {"on_time", "moderate_delay", "severe_delay"}

# Raw BTS records, as the evaluator sends them: original column names,
# FL_DATE instead of our derived calendar columns, plus columns we do not use.
INSTANCES = [
    {
        "FL_DATE": "2025-05-15",
        "OP_UNIQUE_CARRIER": "AA",
        "TAIL_NUM": "N101NN",
        "OP_CARRIER_FL_NUM": 1234,
        "ORIGIN_AIRPORT_ID": 12892,
        "ORIGIN": "LAX",
        "DEST_AIRPORT_ID": 13303,
        "DEST": "MIA",
        "CRS_DEP_TIME": 830,
        "CRS_ARR_TIME": 1650,
        "CRS_ELAPSED_TIME": 320.0,
        "DISTANCE": 2342.0,
    },
    {
        "FL_DATE": "2025-05-16",
        "OP_UNIQUE_CARRIER": "DL",
        "TAIL_NUM": "N302DN",
        "OP_CARRIER_FL_NUM": 2210,
        "ORIGIN_AIRPORT_ID": 10397,
        "ORIGIN": "ATL",
        "DEST_AIRPORT_ID": 11298,
        "DEST": "DFW",
        "CRS_DEP_TIME": 1905,
        "CRS_ARR_TIME": 2040,
        "CRS_ELAPSED_TIME": 155.0,
        "DISTANCE": 731.0,
    },
    # Robustness: unseen carrier/airport, missing TAIL_NUM, empty string,
    # TranStats CSV date format and a numeric value sent as text.
    {
        "FL_DATE": "5/17/2025 12:00:00 AM",
        "OP_UNIQUE_CARRIER": "ZZ",
        "TAIL_NUM": "",
        "OP_CARRIER_FL_NUM": 9,
        "ORIGIN_AIRPORT_ID": 99999,
        "DEST_AIRPORT_ID": 10397,
        "CRS_DEP_TIME": "0615",
        "DISTANCE": 500,
    },
]


def call(method, path, body=None):
    """Return (status, parsed JSON body). HTTP errors are returned, not raised."""
    data = None if body is None else json.dumps(body).encode("utf-8")
    request = Request(
        f"{BASE_URL}{path}",
        data=data,
        headers={"Content-Type": "application/json"},
        method=method,
    )
    try:
        # INFERENCE_URL is set by whoever runs this test (http to the API).
        with urlopen(request, timeout=60) as response:  # nosec B310
            return response.status, json.load(response)
    except HTTPError as exc:
        return exc.code, json.loads(exc.read() or b"null")


def check(condition, message):
    if not condition:
        print(f"FAIL - {message}")
        sys.exit(1)
    print(f"OK   - {message}")


def classify(instances):
    return call("POST", "/classify", {"instances": instances})


def main():
    print(f"A testar API em: {BASE_URL}\n")

    status, health = call("GET", "/health")
    check(status == 200 and health.get("status") == "ok", f"/health -> {health}")

    # 1. Spec format: {"classifications": [...]} with one category per instance.
    status, body = classify(INSTANCES)
    check(status == 200, f"/classify with {len(INSTANCES)} raw BTS records -> {status}")
    check(
        set(body) == {"classifications"}, f"response has only 'classifications': {body}"
    )
    labels = body["classifications"]
    check(len(labels) == len(INSTANCES), "one classification per instance")
    check(set(labels) <= VALID_CATEGORIES, f"valid categories: {labels}")

    # 2. Order preserved: each record alone must give the same answer as in the batch.
    singles = [classify([instance])[1]["classifications"][0] for instance in INSTANCES]
    check(singles == labels, "batch order matches individual requests")

    # 3. Batch inference: larger batch, reversed order must reverse the output.
    big = INSTANCES * 200
    status, body = classify(big)
    check(
        status == 200 and len(body["classifications"]) == len(big),
        f"batch of {len(big)} instances",
    )
    status, body = classify(big[::-1])
    check(
        body["classifications"] == (labels * 200)[::-1],
        "reversed batch -> reversed output",
    )

    # 4. Empty batch.
    status, body = classify([])
    check(status == 200 and body == {"classifications": []}, "empty instances -> []")

    # 5. Invalid requests are rejected with 422 and a meaningful message.
    invalid_cases = {
        "invalid FL_DATE": {"instances": [{**INSTANCES[0], "FL_DATE": "2025-02-30"}]},
        "negative DISTANCE": {"instances": [{**INSTANCES[0], "DISTANCE": -10}]},
        "no FL_DATE": {"instances": [{"OP_UNIQUE_CARRIER": "AA"}]},
        "instances is not a list": {"instances": INSTANCES[0]},
        "missing 'instances'": {"flights": INSTANCES},
    }
    for name, payload in invalid_cases.items():
        status, body = call("POST", "/classify", payload)
        check(status == 422 and body and "detail" in body, f"{name} -> {status}")

    print("\nOK - teste end-to-end concluido!")


if __name__ == "__main__":
    main()
