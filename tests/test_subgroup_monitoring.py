import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score

from src.inference.prediction_log import PredictionLogger
from src.monitoring import subgroups

T0 = datetime(2026, 1, 10, 12, 0, tzinfo=timezone.utc)
MODEL = {"name": "flight-delay-classifier", "alias": "champion", "version": "9"}
# One block of true labels; a group repeats it, so its class mix is fixed.
BLOCK = ["on_time"] * 6 + ["moderate_delay"] * 2 + ["severe_delay"] * 2
WRONG = {
    "on_time": "severe_delay",
    "moderate_delay": "on_time",
    "severe_delay": "moderate_delay",
}


def live_rows(carrier, n, wrong_share=0.0, origin=10397, received_at=T0):
    """n flights of one carrier; `wrong_share` of each block is mispredicted."""
    labels = (BLOCK * (n // len(BLOCK) + 1))[:n]
    n_wrong = round(wrong_share * len(BLOCK))
    predictions = [
        WRONG[y] if i % len(BLOCK) < n_wrong else y for i, y in enumerate(labels)
    ]
    return pd.DataFrame(
        {
            "op_unique_carrier": carrier,
            "origin_airport_id": origin,
            "label": labels,
            "prediction": predictions,
            "received_at": received_at,
        }
    )


def reference(overall=1.0, **groups):
    return {
        "model": MODEL,
        "overall": {"n": 10_000, "macro_f1": overall},
        "groups": {
            "carrier": {k: {"n": 5000, "macro_f1": v} for k, v in groups.items()},
            "origin": {},
        },
    }


def by_group(result, kind="carrier"):
    return {row["group"]: row for row in result["groups"] if row["kind"] == kind}


def test_degraded_airline_is_flagged_while_the_others_stay_ok():
    window = pd.concat(
        [
            live_rows("AA", 1000),
            live_rows("DL", 1000),
            live_rows("WN", 300, wrong_share=0.5),  # only WN degrades
        ]
    )
    result = subgroups.evaluate(window, reference(AA=1.0, DL=1.0, WN=1.0))

    groups = by_group(result)
    assert groups["WN"]["status"] == "alert"
    assert groups["AA"]["status"] == groups["DL"]["status"] == "ok"
    assert result["status"] == "alert"
    assert result["groups"][0]["group"] == "WN"  # worst first
    # The overall metric barely moves: the degradation is local.
    assert result["overall"]["drop"] < subgroups.WARN


def test_same_drop_everywhere_is_not_a_local_degradation():
    """A bad day for everyone (e.g. weather) shows in the overall drop, not per group."""
    window = pd.concat([live_rows(c, 500, wrong_share=0.3) for c in ("AA", "DL", "WN")])
    result = subgroups.evaluate(window, reference(AA=1.0, DL=1.0, WN=1.0))

    assert result["overall"]["drop"] > subgroups.ALERT
    assert {row["status"] for row in result["groups"]} == {"ok"}
    for row in result["groups"]:
        assert row["local_degradation"] == pytest.approx(0, abs=1e-9)


def test_local_degradation_uses_the_group_reference():
    # WN was always weaker (reference 0.6): the same live value is not a drop.
    window = pd.concat([live_rows("AA", 1000), live_rows("WN", 400, wrong_share=0.3)])
    wn_live = subgroups.evaluate(window, reference(AA=1.0, WN=1.0))
    weak_wn = by_group(subgroups.evaluate(window, reference(AA=1.0, WN=0.6)))["WN"]

    overall_drop = wn_live["overall"]["drop"]
    expected = (0.6 - weak_wn["macro_f1"]) - overall_drop
    assert weak_wn["local_degradation"] == pytest.approx(expected)
    assert weak_wn["reference_source"] == "group"
    assert weak_wn["status"] == "ok"
    assert by_group(wn_live)["WN"]["status"] == "alert"


@pytest.mark.parametrize(
    "value,status",
    [(0.0, "ok"), (0.0999, "ok"), (0.10, "warn"), (0.1499, "warn"), (0.15, "alert")],
)
def test_thresholds(value, status):
    assert subgroups.classify(value) == status


def test_small_groups_are_not_scored():
    window = pd.concat([live_rows("AA", 1000), live_rows("XX", 199, wrong_share=1.0)])
    result = subgroups.evaluate(window, reference(AA=1.0))
    assert set(by_group(result)) == {"AA"}
    assert result["insufficient_data"]["carrier"] == 1


def test_group_without_reference_is_compared_with_the_overall_reference():
    window = pd.concat([live_rows("AA", 1000), live_rows("NEW", 300, wrong_share=0.5)])
    row = by_group(subgroups.evaluate(window, reference(overall=0.9, AA=1.0)))["NEW"]
    assert row["reference_source"] == "overall"
    assert row["reference_macro_f1"] == 0.9
    assert row["status"] == "alert"


def test_origin_ids_match_the_reference_whatever_their_type():
    window = live_rows("AA", 300, origin=10397.0)
    ref = reference(AA=1.0)
    ref["groups"]["origin"] = {"10397": {"n": 5000, "macro_f1": 1.0}}
    row = by_group(subgroups.evaluate(window, ref), kind="origin")["10397"]
    assert row["reference_source"] == "group"


def test_no_labels_gives_insufficient_data():
    window = live_rows("AA", 300).assign(label=None)
    result = subgroups.evaluate(window, reference(AA=1.0))
    assert result["status"] == "insufficient_data"
    assert result["groups"] == []


def test_build_reference_matches_sklearn_and_drops_small_groups():
    rng = np.random.default_rng(0)
    n = 3000
    test = pd.DataFrame(
        {
            "OP_UNIQUE_CARRIER": rng.choice(["AA", "DL", "ZZ"], n, p=[0.5, 0.45, 0.05]),
            "ORIGIN_AIRPORT_ID": rng.choice([10397, 12892], n),
        }
    )
    y_true = rng.integers(0, 3, n)
    y_pred = np.where(rng.random(n) < 0.7, y_true, rng.integers(0, 3, n))

    ref = subgroups.build_reference(test, y_true, y_pred, [0, 1, 2], MODEL)

    aa = test["OP_UNIQUE_CARRIER"] == "AA"
    assert ref["groups"]["carrier"]["AA"]["macro_f1"] == pytest.approx(
        f1_score(y_true[aa], y_pred[aa], average="macro")
    )
    assert "ZZ" not in ref["groups"]["carrier"]  # < REFERENCE_MIN_SAMPLES
    assert set(ref["groups"]["origin"]) == {"10397", "12892"}
    assert ref["overall"]["macro_f1"] == pytest.approx(
        f1_score(y_true, y_pred, average="macro")
    )
    assert ref["model"] == MODEL


# --- End to end, on a database written by the API's own logger --------------
def write_db(path, requests):
    logger = PredictionLogger(path, retention_days=0, flush_interval=0.01)
    assert logger.start()
    for request_id, mode, window in requests:
        flights = [
            {
                "FL_DATE": "2026-01-10",
                "OP_UNIQUE_CARRIER": row.op_unique_carrier,
                "OP_CARRIER_FL_NUM": 100 + i,
                "ORIGIN_AIRPORT_ID": row.origin_airport_id,
                "DEST_AIRPORT_ID": 12892,
                "CRS_DEP_TIME": 900,
            }
            for i, row in enumerate(window.itertuples())
        ]
        logger.log(
            request_id=request_id,
            received_at=T0,
            model_info=MODEL,
            feature_names=["FL_DATE", "OP_UNIQUE_CARRIER"],
            flights=flights,
            predictions=list(window["prediction"]),
            mode=mode,
        )
    logger.close()
    logger = PredictionLogger(path, retention_days=0)
    assert logger.start()
    for request_id, mode, window in requests:
        logger.log_labels(
            request_id=request_id,
            mode=mode,
            received_at=T0 + timedelta(days=1),
            labels=list(window["label"]),
            outcomes=[{"ARR_DELAY": None}] * len(window),
        )
    logger.close()


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "predictions.db"
    live = pd.concat([live_rows("AA", 400), live_rows("WN", 300, wrong_share=0.5)])
    # Sandbox traffic where AA is bad: must not count.
    sandbox = live_rows("AA", 400, wrong_share=1.0)
    write_db(path, [("live-1", "live", live), ("sandbox-1", "sandbox", sandbox)])
    return path


def test_only_live_traffic_is_scored(db, tmp_path):
    report = subgroups.run_once(db, reference(AA=1.0, WN=1.0), 24, "live", None)

    groups = by_group(report)
    assert groups["AA"]["n"] == 400 and groups["AA"]["status"] == "ok"
    assert groups["WN"]["status"] == "alert"
    assert report["overall"]["macro_f1"] > 0.8  # the all-wrong sandbox AA is not here
    sandbox = subgroups.run_once(db, reference(AA=1.0, WN=1.0), 24, "sandbox", None)
    assert sandbox["n_labelled"] == 400 and sandbox["overall"]["macro_f1"] == 0


def test_cli_run_writes_report_table_history_and_metrics(db, tmp_path, capsys):
    ref_path = tmp_path / "ref.json"
    ref_path.write_text(json.dumps(reference(AA=1.0, WN=1.0)))
    out = tmp_path / "out"
    args = ["run", "--db", str(db), "--reference", str(ref_path), "--out", str(out)]

    subgroups.main(args)
    subgroups.main(args)

    assert "alert" in capsys.readouterr().out
    report = json.loads((out / "subgroups_report.json").read_text())
    assert report["status"] == "alert" and report["mode"] == "live"
    table = pd.read_csv(out / "subgroups.csv")
    assert list(table["group"])[0] == "WN"
    history = pd.read_csv(out / "subgroups_history.csv")
    assert len(history) == 2 * len(table)  # one round per run
    prom = (out / "subgroups.prom").read_text()
    assert 'flight_delay_subgroup_status{kind="carrier",group="WN"} 2' in prom
    assert 'flight_delay_subgroup_threshold{level="alert"} 0.15' in prom
    assert "flight_delay_subgroup_last_run_success 1" in prom


def test_metrics_before_the_first_run():
    text = subgroups.render_metrics(None, last_run_ok=False)
    assert "flight_delay_subgroup_last_run_success 0" in text
    assert "flight_delay_subgroup_status" not in text
