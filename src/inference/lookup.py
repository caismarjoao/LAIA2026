"""Previous-flight lookup service (Issue #61).

At inference the model cannot see other flights' outcomes in the request, so the
features that use them (previous leg of the aircraft #55, recent arrivals and
departures at the origin #54) are computed from a one-time download of BTS data
kept in a lookup store.

Store: one directory per flight date, `<store>/FL_DATE=YYYY-MM-DD/part-*.parquet`,
sorted by origin, plus `manifest.json` (the feature parameters used to build it)
and an optional `fallback.json` (training means). Dates are the partition key:
a query only opens the days it needs. A second ORIGIN partition level would not
help, because the origin features need the flights ARRIVING at the origin too,
so a day is read once and filtered in memory (a day is ~20k rows).

Query: `FlightLookup.features(flights)` returns the feature columns in the same
order as `flights`. The history rows are concatenated with the flights being
predicted (no outcomes) and the SAME functions used in training
(src/data/previous_leg_features.py, origin_delay_features.py) are applied, with
the same lead_minutes and windows (read from the manifest). Hence no skew.

Rules:
- Only outcomes known before the cutoff (CRS_DEP_TIME - lead_minutes) are used,
  and never the flight itself: its own row is removed from the history by
  (FL_DATE, carrier, flight number, ORIGIN, CRS_DEP_TIME), which matters when the
  flight is part of the download (Issue #89).
- history="previous_days" (default, decision of #89) only uses outcomes dated
  before FL_DATE: the sandbox flights (January 2024) are in the download, and
  the other flights of their day are evaluation flights too.
  history="same_day" uses the days FL_DATE-1 and FL_DATE, as the training
  features do; only safe for flights outside the download (src/inference/eval_flights.py).
- No data (date outside the download, unknown airport or tail number, missing
  fields) never fails: counts and PREV_LEG_STATUS are 0, the other features are
  filled with the training means from fallback.json (or NaN, which the model
  pipeline imputes).

The flights being predicted have no CRS_ARR_TIME/CRS_ELAPSED_TIME (not in the
API). If two flights of the same aircraft are in the same batch, the earlier one
has no scheduled arrival, so the later one gets PREV_LEG_STATUS=2 with missing
delay values instead of a real previous leg.

CLI:
  python -m src.inference.lookup build --raw data/raw/bts --out data/lookup
  python -m src.inference.lookup fallback --store data/lookup --training data/processed/bts.parquet
  python -m src.inference.lookup benchmark --store data/lookup --batch 1000
"""

import argparse
import json
import logging
import math
import os
import resource
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.data.clean_data import clean_data
from src.data.load_data import load_config
from src.data.origin_delay_features import (
    ORIGIN_DELAY_FEATURES,
    ORIGIN_DEPARTURE_FEATURES,
    add_origin_delay_features,
    add_origin_departure_features,
)
from src.data.previous_leg_features import (
    PREVIOUS_LEG_FEATURES,
    PREVIOUS_LEG_STATUS,
    add_previous_leg_features,
)

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "datasets" / "bts_flights_config.yaml"
DEFAULT_RAW = PROJECT_ROOT / "data" / "raw" / "bts"
DEFAULT_STORE = PROJECT_ROOT / "data" / "lookup"
MANIFEST, FALLBACK = "manifest.json", "fallback.json"
HISTORIES = ("same_day", "previous_days")

# config section -> (feature function, feature columns)
SECTIONS = {
    "previous_leg": (add_previous_leg_features, PREVIOUS_LEG_FEATURES),
    "origin_delays": (add_origin_delay_features, ORIGIN_DELAY_FEATURES),
    "origin_departures": (add_origin_departure_features, ORIGIN_DEPARTURE_FEATURES),
}
# Features that mean "no data" with 0 (never filled with a training mean).
COUNT_FEATURES = {"ORIGIN_ARR_COUNT", "ORIGIN_DEP_COUNT", PREVIOUS_LEG_STATUS}

IDENTITY = [
    "FL_DATE",
    "OP_UNIQUE_CARRIER",
    "OP_CARRIER_FL_NUM",
    "ORIGIN_AIRPORT_ID",
    "CRS_DEP_TIME",
]
STORE_COLUMNS = IDENTITY + [
    "TAIL_NUM",
    "DEST_AIRPORT_ID",
    "CRS_ARR_TIME",
    "CRS_ELAPSED_TIME",
    "ARR_DELAY",
    "DEP_DELAY",
    "TAXI_OUT",
]
# Fixed types: a month whose raw CSV had a missing flight number is read as
# float, and days of different months could not be concatenated.
STORE_SCHEMA = pa.schema(
    [
        ("FL_DATE", pa.string()),
        ("OP_UNIQUE_CARRIER", pa.string()),
        ("OP_CARRIER_FL_NUM", pa.int64()),
        ("ORIGIN_AIRPORT_ID", pa.int64()),
        ("CRS_DEP_TIME", pa.int64()),
        ("TAIL_NUM", pa.string()),
        ("DEST_AIRPORT_ID", pa.int64()),
        ("CRS_ARR_TIME", pa.int64()),
        ("CRS_ELAPSED_TIME", pa.float64()),
        ("ARR_DELAY", pa.float64()),
        ("DEP_DELAY", pa.float64()),
        ("TAXI_OUT", pa.float64()),
    ]
)
DEFAULT_LOOKUP_YEARS = [2024, 2025, 2026]


def _iso_date(values: pd.Series) -> pd.Series:
    return pd.to_datetime(values, format="mixed", errors="coerce").dt.normalize()


def _identity_keys(df: pd.DataFrame) -> pd.MultiIndex:
    return pd.MultiIndex.from_arrays(
        [
            _iso_date(df["FL_DATE"]).dt.strftime("%Y-%m-%d").to_numpy(),
            df["OP_UNIQUE_CARRIER"].astype("string").str.strip().str.upper().to_numpy(),
            pd.to_numeric(df["OP_CARRIER_FL_NUM"], errors="coerce").to_numpy(),
            pd.to_numeric(df["ORIGIN_AIRPORT_ID"], errors="coerce").to_numpy(),
            pd.to_numeric(df["CRS_DEP_TIME"], errors="coerce").to_numpy(),
        ]
    )


class FlightLookup:
    def __init__(
        self,
        store: str | Path,
        *,
        lead_minutes: int,
        params: dict[str, dict],
        history: str = "previous_days",
        fallback: dict[str, float] | None = None,
    ):
        if history not in HISTORIES:
            raise ValueError(f"history must be one of {HISTORIES}, got {history!r}")
        unknown = set(params) - set(SECTIONS)
        if unknown:
            raise ValueError(f"Unknown feature sections: {sorted(unknown)}")
        self.store = Path(store)
        self.lead_minutes = lead_minutes
        self.params = params
        self.history = history
        self.fallback = fallback or {}
        self.feature_names = [
            c for s in SECTIONS if s in params for c in SECTIONS[s][1]
        ]
        hours = max(
            [params.get("previous_leg", {}).get("max_gap_hours", 24)]
            + [params[s]["window_hours"] for s in params if s != "previous_leg"]
            + [lead_minutes / 60]
        )
        self.lookback_days = max(1, math.ceil(hours / 24))
        self.last_stats: dict = {}

    @classmethod
    def open(cls, store: str | Path, history: str | None = None) -> "FlightLookup":
        """Open a store built by `build`; the parameters come from its manifest."""
        store = Path(store)
        manifest = json.loads((store / MANIFEST).read_text())
        fallback_path = store / FALLBACK
        fallback = (
            json.loads(fallback_path.read_text()) if fallback_path.exists() else None
        )
        return cls(
            store,
            lead_minutes=manifest["lead_minutes"],
            params=manifest["params"],
            history=history or manifest.get("history", "previous_days"),
            fallback=fallback,
        )

    @classmethod
    def from_env(cls) -> "FlightLookup | None":
        """Enabled only when LOOKUP_STORE_PATH is set (LOOKUP_HISTORY overrides the rule)."""
        path = os.getenv("LOOKUP_STORE_PATH", "").strip()
        if not path:
            return None
        if not (Path(path) / MANIFEST).exists():
            # e.g. the volume is mounted but the store was not copied yet
            logger.warning("Lookup disabled: no store at %s", path)
            return None
        return cls.open(path, history=os.getenv("LOOKUP_HISTORY", "").strip() or None)

    # ---------- query ----------

    def features(self, flights: pd.DataFrame | list[dict]) -> pd.DataFrame:
        """Feature columns for each flight, in the same order as the input."""
        started = time.perf_counter()
        query = _prepare_query(flights)
        result = {name: np.full(len(query), np.nan) for name in self.feature_names}
        dates = _iso_date(query["FL_DATE"])
        usable = dates.notna().to_numpy() & query["CRS_DEP_TIME"].notna().to_numpy()
        stats = {"flights": len(query), "usable": int(usable.sum())}

        if usable.any():
            history, missing_days = self._read_history(dates[usable], query[usable])
            stats.update(history_rows=len(history), days_missing=missing_days)
            positions = np.flatnonzero(usable)
            if self.history == "same_day":
                self._store(
                    result, positions, self._compute(history, query.iloc[positions])
                )
            else:
                history_dates = _iso_date(history["FL_DATE"])
                for day, group in pd.Series(positions).groupby(dates.iloc[positions]):
                    rows = group.to_numpy()
                    before = history[(history_dates < day).to_numpy()]
                    self._store(result, rows, self._compute(before, query.iloc[rows]))

        result = self._fill_fallback(pd.DataFrame(result))
        stats["ms"] = round((time.perf_counter() - started) * 1000, 1)
        self.last_stats = stats
        return result

    @staticmethod
    def _store(result: dict, rows: np.ndarray, computed: pd.DataFrame) -> None:
        for name, values in result.items():
            values[rows] = computed[name].to_numpy(dtype="float64")

    def _fill_fallback(self, result: pd.DataFrame) -> pd.DataFrame:
        for name in COUNT_FEATURES & set(result):
            # Flights without data count 0 / status 0 ("no previous flight").
            result[name] = result[name].fillna(0)
            result[name] = result[name].astype("int8" if "STATUS" in name else "int32")
        for name, value in self.fallback.items():
            if name in result and name not in COUNT_FEATURES:
                result[name] = result[name].fillna(value)
        return result

    def _compute(self, history: pd.DataFrame, queries: pd.DataFrame) -> pd.DataFrame:
        # Flights being predicted come last and have no outcomes: the history
        # rows are the only source of other flights' delays.
        frame = pd.concat([history, queries], ignore_index=True)
        for section, kwargs in self.params.items():
            add_features = SECTIONS[section][0]
            frame = add_features(frame, lead_minutes=self.lead_minutes, **kwargs)
        out = frame.iloc[len(history) :][self.feature_names]
        return out.reset_index(drop=True)

    def _read_history(self, dates: pd.Series, query: pd.DataFrame):
        """Rows of the needed days that can matter to the flights, minus the flights themselves."""
        days = set()
        for day in dates.unique():
            first = day - pd.Timedelta(days=self.lookback_days)
            days.update(pd.date_range(first, day).strftime("%Y-%m-%d"))
        origins = pd.to_numeric(query["ORIGIN_AIRPORT_ID"]).dropna().unique().tolist()
        tails = query["TAIL_NUM"].dropna().unique().tolist()
        # OR of three conditions: arrivals/departures at the origins, same aircraft.
        filters = [
            [("DEST_AIRPORT_ID", "in", origins)],
            [("ORIGIN_AIRPORT_ID", "in", origins)],
            [("TAIL_NUM", "in", tails)],
        ]
        tables, missing = [], 0
        for day in sorted(days):
            files = sorted((self.store / f"FL_DATE={day}").glob("*.parquet"))
            missing += not files
            tables += [
                pq.read_table(f, columns=STORE_COLUMNS, filters=filters).cast(
                    STORE_SCHEMA
                )
                for f in files
            ]
        if not tables:
            return pd.DataFrame(columns=STORE_COLUMNS), missing
        history = pa.concat_tables(tables).to_pandas()
        own = _identity_keys(history).isin(_identity_keys(query))
        return history[~own].reset_index(drop=True), missing


def _prepare_query(flights: pd.DataFrame | list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(flights) if not isinstance(flights, pd.DataFrame) else flights
    df = df.reset_index(drop=True)

    def column(name):
        return df[name] if name in df else pd.Series(np.nan, index=df.index)

    def numeric(name):
        return pd.to_numeric(column(name), errors="coerce")

    tail = column("TAIL_NUM").astype("string").str.strip().str.upper()
    return pd.DataFrame(
        {
            "FL_DATE": column("FL_DATE"),
            "OP_UNIQUE_CARRIER": column("OP_UNIQUE_CARRIER"),
            "OP_CARRIER_FL_NUM": numeric("OP_CARRIER_FL_NUM"),
            "TAIL_NUM": tail.where(tail != "", pd.NA).astype(object),
            "ORIGIN_AIRPORT_ID": numeric("ORIGIN_AIRPORT_ID"),
            "DEST_AIRPORT_ID": numeric("DEST_AIRPORT_ID"),
            "CRS_DEP_TIME": numeric("CRS_DEP_TIME"),
        }
    )


# ---------- build ----------


def lookup_settings(config: dict) -> dict:
    """Feature parameters from the dataset config: the ones training uses."""
    lead = config.get("prediction", {}).get("lead_minutes")
    params = {s: config[s] for s in SECTIONS if config.get(s) is not None}
    if params and lead is None:
        raise ValueError("The features from other flights need prediction.lead_minutes")
    lookup = config.get("lookup", {})
    return {
        "lead_minutes": lead,
        "params": params,
        "years": lookup.get("years", DEFAULT_LOOKUP_YEARS),
        "history": lookup.get("history", "previous_days"),
    }


def build_store(raw_dir: Path, out_dir: Path, config: dict) -> dict:
    """Clean the lookup years exactly like training and write one folder per day.

    Files are processed one at a time (a month each), so memory stays small.
    """
    settings = lookup_settings(config)
    columns = config.get("source", {}).get("columns")
    accepted = set(columns or []) | set((columns or {}).values())
    years = {str(y) for y in settings["years"]}
    files = sorted(
        f
        for year_dir in Path(raw_dir).iterdir()
        if year_dir.is_dir() and year_dir.name in years
        for f in year_dir.glob("*.csv")
    )
    if not files:
        raise FileNotFoundError(f"No CSV files for years {sorted(years)} in {raw_dir}")

    tmp = Path(str(out_dir) + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    rows_in = rows_out = 0
    dates = []
    for path in files:
        raw = pd.read_csv(path, usecols=accepted.__contains__)
        if columns:
            raw = raw.rename(columns=columns)
        rows_in += len(raw)
        cleaned = clean_data(raw, config)
        cleaned = cleaned.assign(FL_DATE=_iso_date(cleaned["FL_DATE"]))[STORE_COLUMNS]
        rows_out += len(cleaned)
        for day, flights in cleaned.groupby("FL_DATE"):
            folder = tmp / f"FL_DATE={day:%Y-%m-%d}"
            folder.mkdir(exist_ok=True)
            flights = flights.assign(FL_DATE=f"{day:%Y-%m-%d}")
            flights = flights.sort_values("ORIGIN_AIRPORT_ID", kind="stable")
            table = pa.Table.from_pandas(
                flights, schema=STORE_SCHEMA, preserve_index=False
            )
            pq.write_table(
                table, folder / f"part-{path.stem}.parquet", compression="zstd"
            )
            dates.append(day)
        logger.info("%s: %d -> %d flights", path.name, len(raw), len(cleaned))

    manifest = {
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "lead_minutes": settings["lead_minutes"],
        "params": settings["params"],
        "history": settings["history"],
        "years": sorted(years),
        "rows_raw": rows_in,
        "rows": rows_out,
        "days": len(set(dates)),
        "first_date": f"{min(dates):%Y-%m-%d}",
        "last_date": f"{max(dates):%Y-%m-%d}",
    }
    (tmp / MANIFEST).write_text(json.dumps(manifest, indent=2))
    shutil.rmtree(out_dir, ignore_errors=True)
    tmp.rename(out_dir)
    return manifest


def build_fallback(store: Path, training: Path) -> dict:
    """Training means of the numeric features, used when there is no data in the window."""
    lookup = FlightLookup.open(store)
    names = [n for n in lookup.feature_names if n not in COUNT_FEATURES]
    available = set(pq.ParquetFile(training).schema.names)
    names = [n for n in names if n in available]
    if not names:
        raise ValueError(
            f"{training} has none of the lookup features; process it with the "
            "feature sections enabled in the dataset config"
        )
    means = pd.read_parquet(training, columns=names).mean()
    fallback = {name: float(value) for name, value in means.items() if pd.notna(value)}
    (Path(store) / FALLBACK).write_text(json.dumps(fallback, indent=2))
    return fallback


# ---------- benchmark ----------


def benchmark(store: Path, batch: int, runs: int, seed: int = 0) -> dict:
    """Latency and peak memory for batches of real flights of the store.

    The flights come from the download itself (the hard case: their own rows
    must be excluded), at random dates.
    """
    lookup = FlightLookup.open(store)
    days = sorted(p for p in Path(store).glob("FL_DATE=*") if p.is_dir())
    rng = np.random.default_rng(seed)
    times, history_rows = [], []
    for _ in range(runs):
        # A batch is a few consecutive days, like leaderboard rounds.
        start = int(rng.integers(0, len(days)))
        frames = [
            pd.read_parquet(f)
            for d in days[start : start + 2]
            for f in d.glob("*.parquet")
        ]
        sample = pd.concat(frames).sample(batch, random_state=int(rng.integers(1e9)))
        lookup.features(sample)
        times.append(lookup.last_stats["ms"])
        history_rows.append(lookup.last_stats["history_rows"])
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_mb = peak / (1024 * 1024 if sys.platform == "darwin" else 1024)
    return {
        "batch": batch,
        "runs": runs,
        "ms_median": float(np.median(times)),
        "ms_p95": float(np.percentile(times, 95)),
        "ms_max": float(max(times)),
        "history_rows_median": int(np.median(history_rows)),
        "peak_rss_mb": round(peak_mb, 1),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build", help="build the store from the raw BTS CSV files")
    build.add_argument("--raw", default=DEFAULT_RAW)
    build.add_argument("--out", default=DEFAULT_STORE)
    build.add_argument("--config", default=DEFAULT_CONFIG)
    fill = sub.add_parser("fallback", help="training means for windows without data")
    fill.add_argument("--store", default=DEFAULT_STORE)
    fill.add_argument("--training", required=True, help="processed training Parquet")
    bench = sub.add_parser("benchmark", help="latency and memory of a batch query")
    bench.add_argument("--store", default=DEFAULT_STORE)
    bench.add_argument("--batch", type=int, default=1000)
    bench.add_argument("--runs", type=int, default=10)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    if args.command == "build":
        manifest = build_store(args.raw, Path(args.out), dict(load_config(args.config)))
        print(json.dumps(manifest, indent=2))
    elif args.command == "fallback":
        print(json.dumps(build_fallback(args.store, args.training), indent=2))
    else:
        print(json.dumps(benchmark(args.store, args.batch, args.runs), indent=2))


if __name__ == "__main__":
    main()
