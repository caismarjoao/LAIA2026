"""Smoke test of the deployed inference API (Issue #76).

Called by deploy/deploy_vm.sh once /health answers, before the image is
recorded as the current one; a failure fails the deployment.

  docker exec -i <container> python - [--url http://127.0.0.1:8080] < deploy/smoke_test.py

Standard library only, so it runs with the Python of any inference image; the
script comes from the checkout (stdin), so a rollback to an image built before
this file existed is checked too.

Checks, against the real champion:
- GET /health -> 200, {"status": "ok", "model": {"name", "version", ...}};
- POST /classify with a small batch shaped like the evaluator's requests (raw
  BTS columns, a field the model does not use, a missing TAIL_NUM) -> 200,
  exactly {"classifications": [...]}, one valid category per instance.

The requests use mode "smoke": the prediction log keeps them apart from the
live/sandbox traffic that performance, drift and subgroup monitoring read.
"""

import argparse
import json
import sys
import urllib.error
import urllib.request

CATEGORIES = {"on_time", "moderate_delay", "severe_delay"}
MODE = "smoke"

INSTANCES = [
    {
        "FL_DATE": "2026-01-15",
        "OP_UNIQUE_CARRIER": "DL",
        "TAIL_NUM": "N123DL",
        "OP_CARRIER_FL_NUM": 1234,
        "ORIGIN_AIRPORT_ID": 10397,  # ATL
        "DEST_AIRPORT_ID": 13930,  # ORD
        "CRS_DEP_TIME": 830,
        "DISTANCE": 606.0,
    },
    {
        # As the evaluator sends it: original columns the model does not use.
        "FL_DATE": "2026-01-15",
        "OP_UNIQUE_CARRIER": "AA",
        "TAIL_NUM": "N456AA",
        "OP_CARRIER_FL_NUM": 2001,
        "ORIGIN_AIRPORT_ID": 11298,  # DFW
        "ORIGIN": "DFW",
        "DEST_AIRPORT_ID": 12892,  # LAX
        "DEST": "LAX",
        "CRS_DEP_TIME": 1745,
        "CRS_ARR_TIME": 1900,
        "DISTANCE": 1235.0,
    },
    {
        # TAIL_NUM missing: goes through the model's imputation.
        "FL_DATE": "2026-01-15",
        "OP_UNIQUE_CARRIER": "UA",
        "OP_CARRIER_FL_NUM": 512,
        "ORIGIN_AIRPORT_ID": 12478,  # JFK
        "DEST_AIRPORT_ID": 12892,  # LAX
        "CRS_DEP_TIME": 2155,
        "DISTANCE": 2475.0,
    },
]


def request_body(request_id: str) -> dict:
    return {"request_id": request_id, "mode": MODE, "instances": INSTANCES}


def http_json(method: str, url: str, body=None, timeout: float = 30.0):
    """(status, parsed JSON or None). HTTP errors are returned, not raised."""
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(
        url, data=data, method=method, headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # nosec B310
            status, raw = response.status, response.read()
    except urllib.error.HTTPError as err:
        status, raw = err.code, err.read()
    try:
        return status, json.loads(raw)
    except ValueError:
        return status, None


def check_health(status: int, body) -> list[str]:
    if status != 200:
        return [f"/health returned HTTP {status}: {body}"]
    if not isinstance(body, dict) or body.get("status") != "ok":
        return [f"/health status is not ok: {body}"]
    model = body.get("model")
    if not isinstance(model, dict) or not model.get("name") or not model.get("version"):
        return [f"/health has no model name/version: {body}"]
    return []


def check_classify(status: int, body, expected: int) -> list[str]:
    if status != 200:
        return [f"/classify returned HTTP {status}: {body}"]
    if not isinstance(body, dict) or set(body) != {"classifications"}:
        return [f'/classify body is not {{"classifications": [...]}}: {body}']
    labels = body["classifications"]
    if not isinstance(labels, list) or len(labels) != expected:
        return [f"/classify returned {labels!r} for {expected} instances"]
    invalid = [label for label in labels if label not in CATEGORIES]
    if invalid:
        return [f"/classify returned unknown categories {invalid}"]
    return []


def run(base_url: str, request_id: str, timeout: float) -> list[str]:
    base_url = base_url.rstrip("/")
    try:
        errors = check_health(*http_json("GET", f"{base_url}/health", timeout=timeout))
        if errors:
            return errors
        status, body = http_json(
            "POST", f"{base_url}/classify", request_body(request_id), timeout
        )
    except (urllib.error.URLError, OSError) as err:  # refused, timeout, reset
        return [f"cannot reach {base_url}: {err}"]
    errors = check_classify(status, body, len(INSTANCES))
    if not errors:
        print(f"/classify -> {body['classifications']}")
    return errors


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--request-id", default="smoke-test")
    parser.add_argument("--timeout", type=float, default=30.0)
    args = parser.parse_args(argv)

    errors = run(args.url, args.request_id, args.timeout)
    for error in errors:
        print(f"SMOKE TEST FAILED: {error}", file=sys.stderr)
    if errors:
        return 1
    print(f"OK - smoke test passed ({len(INSTANCES)} flights)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
