"""Score the same flights with several model versions (evidence for the report, #97).

The leaderboard only shows how the version that was serving did on the flights
it received, so versions are compared on different flights (and different hours
of the day). This script puts every version on the SAME flights, with the same
input path as /classify (FlightInstance -> to_model_features -> predict_flights):

- logged: the labelled live flights of the prediction log plus one request of
  each version from the sandbox (the sandbox repeats the same flights), read
  from a copy of the log (README_VM.md, section 6). It also checks that each
  version reproduces the predictions it logged in production;
- raw: BTS monthly CSV files (any period, e.g. the 2023 test months and 2024),
  read with the columns of `source.columns` and the same row selection and
  target as the training pipeline (clean_data, create_delay_class).

Models: NAME=URI, where URI is anything mlflow.sklearn.load_model accepts
(models:/flight-delay-classifier/20 or a local copy of the model directory).
Only for models whose input is the request fields (no lookup features).

  python -m scripts.rescore_versions logged --db predictions_export.db \
      --model v9=models:/flight-delay-classifier/9 --model v20=... \
      --out reports/evidence/logged_rescored.csv
  python -m scripts.rescore_versions raw --csv data/raw/bts/2024/2024_0*.csv \
      --model v20=... --out reports/evidence/raw_rescored.parquet
"""

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pandas as pd

from src.data.feature_engineering import create_delay_class
from src.data.load_data import load_config, load_csv
from src.inference.predict import predict_flights
from src.inference.schemas import CLASS_LABELS, FlightInstance

CONFIG_PATH = Path("configs/datasets/bts_flights_config.yaml")
REQUEST_FIELDS = [
    "FL_DATE",
    "CRS_DEP_TIME",
    "DISTANCE",
    "OP_UNIQUE_CARRIER",
    "TAIL_NUM",
    "ORIGIN_AIRPORT_ID",
    "DEST_AIRPORT_ID",
    "OP_CARRIER_FL_NUM",
]
CHUNK = 250_000

_LOGGED = """
SELECT p.mode, p.request_id, p.instance_index, p.received_at, p.model_version,
       p.prediction, p.features_json, l.label
FROM predictions p JOIN labels l USING (request_id, instance_index)
WHERE p.mode = 'live'
   OR p.request_id IN (SELECT MIN(request_id) FROM predictions
                       WHERE mode = 'sandbox' GROUP BY model_version)
"""


def load_models(specs: list[str]) -> dict:
    import mlflow.sklearn

    models = {}
    for spec in specs:
        name, _, uri = spec.partition("=")
        if not name or not uri:
            raise SystemExit(f"--model must be NAME=URI, got {spec!r}")
        models[name] = mlflow.sklearn.load_model(uri)
    return models


def to_flights(records: list[dict]) -> list[dict]:
    """The model input of /classify for each request-like record."""
    return [FlightInstance(**r).to_model_features() for r in records]


def score(models: dict, flights: list[dict]) -> dict:
    return {f"pred_{name}": predict_flights(m, flights) for name, m in models.items()}


def rescore_logged(db_path: Path, models: dict) -> pd.DataFrame:
    with closing(sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)) as conn:
        df = pd.read_sql_query(_LOGGED, conn)
    flights = to_flights([json.loads(f) for f in df.pop("features_json")])
    df = df.assign(**score(models, flights))
    for name in models:
        # Registry name "v20" <-> logged model_version "20".
        same = df["model_version"] == name.lstrip("v")
        if same.any():
            agree = (df.loc[same, f"pred_{name}"] == df.loc[same, "prediction"]).mean()
            print(
                f"{name}: matches the logged prediction on {agree:.2%} of {same.sum()}"
            )
    return df


def read_raw(path: Path, config: dict) -> pd.DataFrame:
    """One raw month: request fields + target, with the training row selection."""
    columns = config["source"]["columns"]
    target = config["target"]
    filters = config["filters"]["include"]
    wanted = set(REQUEST_FIELDS) | set(filters) | {target["input_column"]}
    raw_names = {raw for raw, name in columns.items() if name in wanted} | wanted
    df = load_csv(path, usecols=raw_names.__contains__).rename(columns=columns)
    keep = pd.Series(True, index=df.index)
    for column, accepted in filters.items():
        keep &= df[column].isin(accepted)
    keep &= df[REQUEST_FIELDS + [target["input_column"]]].notna().all(axis=1)
    df = df.loc[keep, REQUEST_FIELDS + [target["input_column"]]].copy()
    df["FL_DATE"] = pd.to_datetime(df["FL_DATE"], format="mixed").dt.strftime(
        "%Y-%m-%d"
    )
    df = create_delay_class(df, config)
    df["label"] = df.pop(target["output_column"]).map(CLASS_LABELS)
    return df.reset_index(drop=True)


def rescore_raw(paths: list[Path], models: dict) -> pd.DataFrame:
    config = load_config(CONFIG_PATH)
    parts = []
    for path in paths:
        df = read_raw(path, config)
        preds = {f"pred_{name}": [] for name in models}
        for start in range(0, len(df), CHUNK):
            chunk = df.iloc[start : start + CHUNK][REQUEST_FIELDS]
            records = chunk.astype(object).where(chunk.notna(), None)
            for key, values in score(
                models, to_flights(records.to_dict("records"))
            ).items():
                preds[key].extend(values)
        keep = ["FL_DATE", "CRS_DEP_TIME", "OP_UNIQUE_CARRIER", "ORIGIN_AIRPORT_ID"]
        parts.append(df[keep + ["label"]].assign(**preds))
        print(f"{path.name}: {len(df)} flights", flush=True)
    return pd.concat(parts, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("source", choices=["logged", "raw"])
    parser.add_argument("--model", action="append", required=True, help="NAME=URI")
    parser.add_argument("--db", type=Path, help="copy of the prediction log (logged)")
    parser.add_argument("--csv", type=Path, nargs="+", help="raw BTS CSV files (raw)")
    parser.add_argument("--out", type=Path, required=True, help=".csv or .parquet")
    args = parser.parse_args()

    models = load_models(args.model)
    if args.source == "logged":
        if args.db is None:
            parser.error("logged needs --db")
        df = rescore_logged(args.db, models)
    else:
        if not args.csv:
            parser.error("raw needs --csv")
        df = rescore_raw(sorted(args.csv), models)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.suffix == ".parquet":
        df.to_parquet(args.out, index=False)
    else:
        df.to_csv(args.out, index=False)
    print(f"{len(df)} rows -> {args.out}")


if __name__ == "__main__":
    main()
