"""Are the leaderboard's flights in our BTS download? (Issue #89)

The leaderboard forbids looking up the real outcomes of the flights it
evaluates. The previous-flight lookup (#61) reads outcomes from the BTS
download, so this check takes every flight logged on /classify (per mode) and
searches it in the lookup store by (FL_DATE, carrier, flight number, ORIGIN,
CRS_DEP_TIME).

For each mode it reports:
- the flight dates requested and how many fall inside the download's dates;
- how many flights were found in the download (exact key match);
- the lookup rule that is safe for them: if any flight is in the download,
  only outcomes from days before FL_DATE (history="previous_days").

The store only has the flights kept by the training cleaning (not cancelled or
diverted), so a flight inside the download's dates that is not found was most
likely cancelled or diverted.

CLI (on the VM: the image has the code and the log; the Train workflow builds the store):
  python -m src.inference.eval_flights --db /app/logs/predictions.db --store /app/lookup/store
"""

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from src.inference.lookup import DEFAULT_STORE, IDENTITY, MANIFEST, _identity_keys

_QUERY = """
SELECT mode, fl_date AS FL_DATE, op_unique_carrier AS OP_UNIQUE_CARRIER,
       op_carrier_fl_num AS OP_CARRIER_FL_NUM,
       origin_airport_id AS ORIGIN_AIRPORT_ID, crs_dep_time AS CRS_DEP_TIME,
       MIN(received_at) AS first_requested, COUNT(*) AS times_requested
FROM predictions
GROUP BY 1, 2, 3, 4, 5, 6
"""


def logged_flights(db_path) -> pd.DataFrame:
    """Distinct flights requested on /classify, per mode (a flight sent twice counts once)."""
    # sqlite3's own context manager only ends the transaction; closing() closes it.
    with closing(sqlite3.connect(f"file:{Path(db_path)}?mode=ro", uri=True)) as conn:
        flights = pd.read_sql_query(_QUERY, conn)
    flights["mode"] = flights["mode"].fillna("unknown")
    return flights


def find_in_store(flights: pd.DataFrame, store) -> pd.Series:
    """True for each flight that is in the lookup store (exact key match)."""
    store = Path(store)
    dates = pd.to_datetime(flights["FL_DATE"], format="mixed", errors="coerce")
    found = pd.Series(False, index=flights.index)
    for day, rows in flights.groupby(dates.dt.strftime("%Y-%m-%d")):
        files = sorted((store / f"FL_DATE={day}").glob("*.parquet"))
        if not files:
            continue
        download = pd.concat(
            [pq.read_table(f, columns=IDENTITY).to_pandas() for f in files]
        )
        found[rows.index] = _identity_keys(rows).isin(_identity_keys(download))
    return found


def check(db_path, store) -> dict:
    manifest = json.loads((Path(store) / MANIFEST).read_text())
    first, last = manifest["first_date"], manifest["last_date"]
    flights = logged_flights(db_path)
    flights["in_store"] = find_in_store(flights, store)
    dates = pd.to_datetime(flights["FL_DATE"], format="mixed", errors="coerce")
    flights["in_download_dates"] = dates.between(first, last)

    report = {"download": {"first_date": first, "last_date": last}, "modes": {}}
    for mode, group in flights.groupby("mode"):
        group_dates = dates[group.index]
        n_found = int(group["in_store"].sum())
        report["modes"][mode] = {
            "flights": len(group),
            "requests_first": group["first_requested"].min(),
            "requests_last": group["first_requested"].max(),
            "flight_date_min": f"{group_dates.min():%Y-%m-%d}",
            "flight_date_max": f"{group_dates.max():%Y-%m-%d}",
            "distinct_flight_dates": int(group_dates.nunique()),
            "in_download_dates": int(group["in_download_dates"].sum()),
            "found_in_download": n_found,
            "found_share": round(n_found / len(group), 4),
            "safe_history": "previous_days" if n_found else "same_day",
        }
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--db", required=True, help="predictions.db (SQLite)")
    parser.add_argument("--store", default=DEFAULT_STORE, help="lookup store (#61)")
    parser.add_argument("--out", help="write the report as JSON")
    args = parser.parse_args(argv)

    report = check(args.db, args.store)
    text = json.dumps(report, indent=2)
    print(text)
    if args.out:
        Path(args.out).write_text(text)


if __name__ == "__main__":
    main()
