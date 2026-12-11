"""Check of the leaderboard flights against the BTS download (src/inference/eval_flights.py)."""

import json
from datetime import datetime, timezone

import pandas as pd

from src.inference import eval_flights
from src.inference.lookup import build_store
from src.inference.prediction_log import PredictionLogger
from tests.test_lookup import CONFIG, flight, write_raw

FEATURES = ["FL_DATE", "CRS_DEP_TIME", "OP_UNIQUE_CARRIER"]
API_FIELDS = [
    "FL_DATE",
    "OP_UNIQUE_CARRIER",
    "OP_CARRIER_FL_NUM",
    "ORIGIN_AIRPORT_ID",
    "DEST_AIRPORT_ID",
    "CRS_DEP_TIME",
]


def log(db, request_id, flights, mode):
    logger = PredictionLogger(db, retention_days=0)
    assert logger.start()
    logger.log(
        request_id=request_id,
        received_at=datetime(2026, 12, 10, 12, tzinfo=timezone.utc),
        model_info={"name": "m", "alias": "champion", "version": "1"},
        feature_names=FEATURES,
        flights=[{k: f[k] for k in API_FIELDS} for f in flights],
        predictions=["on_time"] * len(flights),
        mode=mode,
    )
    logger.close()


def test_sandbox_in_download_live_after_it(tmp_path):
    downloaded = [flight("N1", 10001, 10002, 600), flight("N2", 10002, 10003, 900)]
    write_raw(tmp_path / "raw", downloaded)
    build_store(tmp_path / "raw", tmp_path / "store", CONFIG)
    db = tmp_path / "predictions.db"
    # Sandbox: the two downloaded flights (one sent twice) + one not in the
    # download on a downloaded day (e.g. a cancelled flight).
    not_downloaded = {**downloaded[0], "OP_CARRIER_FL_NUM": 4321}
    log(db, "s1", downloaded, "sandbox")
    log(db, "s2", [downloaded[0], not_downloaded], "sandbox")
    log(db, "l1", [{**downloaded[0], "FL_DATE": "2026-12-09"}], "live")

    report = eval_flights.check(db, tmp_path / "store")

    sandbox, live = report["modes"]["sandbox"], report["modes"]["live"]
    assert sandbox["flights"] == 3  # distinct flights
    assert sandbox["in_download_dates"] == 3
    assert sandbox["found_in_download"] == 2
    assert sandbox["safe_history"] == "previous_days"
    assert live["found_in_download"] == live["in_download_dates"] == 0
    assert live["flight_date_min"] == "2026-12-09"
    assert live["safe_history"] == "same_day"


def test_cli_writes_the_report(tmp_path, capsys):
    write_raw(tmp_path / "raw", [flight("N1", 10001, 10002, 600)])
    build_store(tmp_path / "raw", tmp_path / "store", CONFIG)
    db = tmp_path / "predictions.db"
    log(db, "r1", [flight("N1", 10001, 10002, 600)], None)

    eval_flights.main(
        ["--db", str(db), "--store", str(tmp_path / "store")]
        + ["--out", str(tmp_path / "report.json")]
    )

    report = json.loads((tmp_path / "report.json").read_text())
    assert report["modes"]["unknown"]["found_share"] == 1.0
    assert report["download"]["first_date"] == "2024-03-01"
    assert '"unknown"' in capsys.readouterr().out
    assert pd.Timestamp(report["download"]["last_date"]) >= pd.Timestamp("2024-03-01")
