"""Model Registry steps of the model deployment (Issue #74).

Run by deploy/deploy_model.sh inside the inference image, which has MLflow, the
API code and the MLflow credentials (environment), with the script on stdin:

  docker run --rm -i --network host -e MLFLOW_TRACKING_URI ... <image> \
      python - <command> [args] < deploy/model_registry.py

Commands (results on stdout, one line, for the shell script):
  served                       version the running API reports on /health, or "none"
  champion                     version with the champion alias, or "none"
  check VERSION                load that version and predict a small batch exactly as
                               /classify does (contract check, features from other
                               flights from the lookup store): catches a broken model
                               BEFORE the API restarts
  promote VERSION              manual promotion (dispatch input, e.g. rollback)
  rollback --to V --failed W   champion back to V; W is tagged deploy_failed
  record VERSION key=value...  deployment tags on the version (deployed_at, image...)
"""

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone

DEFAULT_MODEL_NAME = "flight-delay-classifier"
CHAMPION_ALIAS = "champion"
HEALTH_URL = "http://127.0.0.1:8080/health"

# Two flights in the evaluator's format (one without TAIL_NUM), as in smoke_test.py.
# The date is inside the lookup store (2024-2026), so the features from other
# flights come from real history; with a store open, its last date is used.
CHECK_DATE = "2025-06-16"
CHECK_INSTANCES = [
    {
        "FL_DATE": CHECK_DATE,
        "OP_UNIQUE_CARRIER": "DL",
        "TAIL_NUM": "N123DL",
        "OP_CARRIER_FL_NUM": 1234,
        "ORIGIN_AIRPORT_ID": 10397,
        "DEST_AIRPORT_ID": 13930,
        "CRS_DEP_TIME": 830,
        "DISTANCE": 606.0,
    },
    {
        "FL_DATE": CHECK_DATE,
        "OP_UNIQUE_CARRIER": "UA",
        "OP_CARRIER_FL_NUM": 512,
        "ORIGIN_AIRPORT_ID": 12478,
        "DEST_AIRPORT_ID": 12892,
        "CRS_DEP_TIME": 2155,
        "DISTANCE": 2475.0,
    },
]


def model_name() -> str:
    # Same variable and default as the API (src/inference/model_loader.py).
    return os.getenv("MODEL_NAME", DEFAULT_MODEL_NAME)


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def served_version(url: str = HEALTH_URL, timeout: float = 10) -> str:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:  # nosec B310
            body = json.load(response)
        return str(body["model"]["version"])
    except (urllib.error.URLError, OSError, ValueError, KeyError, TypeError):
        return "none"


def champion_version(client) -> str:
    from mlflow.exceptions import MlflowException

    try:
        return str(
            client.get_model_version_by_alias(model_name(), CHAMPION_ALIAS).version
        )
    except MlflowException:
        return "none"


def check_version(version: str, load_model=None) -> list[str]:
    """Labels predicted by `version` for CHECK_INSTANCES (raises if it is broken).

    Same steps as the API: the startup checks (model contract, lookup store when
    the model uses features from other flights, src/inference/api.py) and the
    /classify path (request features + lookup features, then predict). The
    container gets the same LOOKUP_STORE_PATH and mount as the API.
    """
    from src.inference.predict import predict_flights
    from src.inference.schemas import FlightInstance

    if load_model is None:
        import mlflow.sklearn

        load_model = mlflow.sklearn.load_model
    model = load_model(f"models:/{model_name()}/{version}")
    names, lookup = api_startup_checks(model)

    # A date with history in the store; set before the calendar is derived.
    date = (lookup.describe().get("last_date") if lookup else None) or CHECK_DATE
    flights = [
        FlightInstance(**{**i, "FL_DATE": date}).to_model_features()
        for i in CHECK_INSTANCES
    ]
    if lookup is not None:
        from src.inference.predict import add_lookup_features

        flights = add_lookup_features(lookup, names, flights)
    labels = predict_flights(model, flights)
    if len(labels) != len(flights):
        raise RuntimeError(f"{len(labels)} predictions for {len(flights)} flights")
    return labels


def api_startup_checks(model):
    """(lookup feature names, lookup store or None), as the API starts (#67).

    Raises like the API would: a wrong or leaky model, or a model that needs
    features from other flights without a usable lookup store.
    """
    try:
        from src.inference.api import _open_lookup
        from src.inference.contract import assert_model_contract
    except ImportError:
        # Deployed image older than #67: its API has no such checks either.
        return [], None
    names = assert_model_contract(model)
    return names, _open_lookup(names)


def rollback(client, to_version: str, failed_version: str, reason: str) -> None:
    from src.models.promote_model import promote_manually

    promote_manually(model_name(), to_version, client)
    tags = {
        "deploy_failed": "true",
        "deploy_failed_at": now(),
        "deploy_failed_reason": reason[:4900],
        "rolled_back_to": to_version,
    }
    for key, value in tags.items():
        client.set_model_version_tag(model_name(), failed_version, key, value)


def record(client, version: str, tags: dict[str, str]) -> None:
    for key, value in {"deployed_at": now(), **tags}.items():
        client.set_model_version_tag(model_name(), version, key, value)


def parse_tags(pairs: list[str]) -> dict[str, str]:
    tags = {}
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep or not key:
            raise SystemExit(f"expected key=value, got {pair!r}")
        tags[key] = value
    return tags


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    served = sub.add_parser("served")
    served.add_argument("--url", default=HEALTH_URL)
    sub.add_parser("champion")
    for name in ("check", "promote"):
        sub.add_parser(name).add_argument("version")
    back = sub.add_parser("rollback")
    back.add_argument("--to", required=True)
    back.add_argument("--failed", required=True)
    back.add_argument("--reason", default="deployment checks failed")
    rec = sub.add_parser("record")
    rec.add_argument("version")
    rec.add_argument("tags", nargs="*")
    return parser


def main(argv=None, client=None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "served":
        print(served_version(args.url))
        return 0
    if args.command == "check":
        labels = check_version(args.version)
        print(f"OK - version {args.version} predicts {labels}")
        return 0

    if client is None:
        from mlflow import MlflowClient

        client = MlflowClient()
    if args.command == "champion":
        print(champion_version(client))
    elif args.command == "promote":
        from src.models.promote_model import promote_manually

        promote_manually(model_name(), args.version, client)
    elif args.command == "rollback":
        rollback(client, args.to, args.failed, args.reason)
        print(
            f"Champion back to version {args.to}; version {args.failed} marked failed"
        )
    else:
        record(client, args.version, parse_tags(args.tags))
        print(f"Deployment of version {args.version} recorded in the Model Registry")
    return 0


if __name__ == "__main__":
    sys.exit(main())
