"""Quality gate for Staging -> Production (champion) promotion (Issue #70).

At the end of each training run the new candidate and the current champion are
evaluated on the same holdout (the temporal test period, already in memory).
Registered versions are refit on training + test data, so they cannot be
evaluated on the test period; the comparison uses each version's *selection*
model instead (trained only before the test period and logged in its selection
run, linked through the `selection_run_id` version tag).

The candidate is promoted only if:
  1. its macro-F1 on the holdout beats the champion's by at least MIN_GAIN, and
  2. no important subgroup (airline, origin airport with at least
     SUBGROUP_MIN_FLIGHTS holdout flights) loses more than MAX_SUBGROUP_DROP of
     macro-F1.

If the champion cannot be evaluated on the holdout (e.g. it was trained with a
different feature set), the gate falls back to comparing the stored test
macro-F1 and records why.
"""

import os

import mlflow
import pandas as pd
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from sklearn.metrics import f1_score

from src.models.tracking import SUBGROUP_COLUMNS, subgroup_metrics

MIN_GAIN = float(os.environ.get("PROMOTION_MIN_GAIN") or "0.002")
MAX_SUBGROUP_DROP = float(os.environ.get("PROMOTION_MAX_SUBGROUP_DROP") or "0.02")
SUBGROUP_MIN_FLIGHTS = int(os.environ.get("PROMOTION_SUBGROUP_MIN_FLIGHTS") or "1000")


def selection_model_uri(version, client=None) -> str:
    """URI of the selection model behind a registered version.

    Versions from #65 on point to their selection run through the
    `selection_run_id` tag; older versions were registered from the selection
    run itself, so the version's own run holds the selection model.
    """
    client = client or MlflowClient()
    run_id = (version.tags or {}).get("selection_run_id") or version.run_id
    experiment_id = client.get_run(run_id).info.experiment_id
    logged = client.search_logged_models(
        experiment_ids=[experiment_id], filter_string=f"source_run_id = '{run_id}'"
    )
    if not logged:
        raise MlflowException(f"no logged model in run {run_id}")
    return logged[0].model_uri


def macro_f1(y_true, y_pred, labels) -> float:
    return float(
        f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    )


def compare_on_holdout(X, y, candidate_pred, champion_pred, labels):
    """Macro-F1 of both models on the same flights, overall and per subgroup.

    Returns (summary dict, subgroup DataFrame with one row per subgroup value).
    """
    summary = {
        "n_holdout": len(y),
        "candidate_f1_macro": macro_f1(y, candidate_pred, labels),
        "champion_f1_macro": macro_f1(y, champion_pred, labels),
    }
    summary["gain"] = summary["candidate_f1_macro"] - summary["champion_f1_macro"]

    tables = []
    for column, label in SUBGROUP_COLUMNS.items():
        if column not in X:
            continue
        cand = subgroup_metrics(X[column], y, candidate_pred, labels)
        champ = subgroup_metrics(X[column], y, champion_pred, labels)
        merged = cand[[column, "n_flights", "f1_macro"]].merge(
            champ[[column, "f1_macro"]], on=column, suffixes=("_candidate", "_champion")
        )
        merged = merged.rename(columns={column: "group"})
        merged.insert(0, "subgroup", label)
        tables.append(merged)
    subgroups = (
        pd.concat(tables, ignore_index=True)
        if tables
        else pd.DataFrame(
            columns=[
                "subgroup",
                "group",
                "n_flights",
                "f1_macro_candidate",
                "f1_macro_champion",
            ]
        )
    )
    subgroups["drop"] = subgroups["f1_macro_champion"] - subgroups["f1_macro_candidate"]
    return summary, subgroups


def decide(
    summary: dict,
    subgroups: pd.DataFrame,
    min_gain: float | None = None,
    max_drop: float | None = None,
    min_flights: int | None = None,
) -> dict:
    """Apply the promotion rules; returns the decision with its reasons."""
    min_gain = MIN_GAIN if min_gain is None else min_gain
    max_drop = MAX_SUBGROUP_DROP if max_drop is None else max_drop
    min_flights = SUBGROUP_MIN_FLIGHTS if min_flights is None else min_flights

    important = subgroups[subgroups["n_flights"] >= min_flights]
    degraded = important[important["drop"] > max_drop].sort_values(
        "drop", ascending=False
    )
    worst = important.sort_values("drop", ascending=False).head(1)

    reasons = []
    gain_ok = summary["gain"] >= min_gain
    reasons.append(
        f"macro-F1 gain {summary['gain']:+.4f} "
        f"({summary['candidate_f1_macro']:.4f} vs {summary['champion_f1_macro']:.4f}) "
        f"{'>=' if gain_ok else '<'} required {min_gain:+.4f}"
    )
    if len(degraded):
        listed = ", ".join(
            f"{r.subgroup}={r.group} ({r.drop:+.4f})"
            for r in degraded.head(5).itertuples()
        )
        reasons.append(
            f"{len(degraded)} subgroup(s) with >= {min_flights} flights drop more "
            f"than {max_drop:.4f}: {listed}"
        )
    else:
        reasons.append(
            f"no subgroup with >= {min_flights} flights drops more than {max_drop:.4f}"
        )

    return {
        "promote": bool(gain_ok and degraded.empty),
        "method": "same_holdout",
        "rules": {
            "min_gain": min_gain,
            "max_subgroup_drop": max_drop,
            "subgroup_min_flights": min_flights,
        },
        **summary,
        "n_subgroups_checked": int(len(important)),
        "n_subgroups_degraded": int(len(degraded)),
        "worst_subgroup": (
            {
                "subgroup": worst["subgroup"].iloc[0],
                "group": str(worst["group"].iloc[0]),
                "drop": float(worst["drop"].iloc[0]),
            }
            if len(worst)
            else None
        ),
        "reasons": reasons,
    }


def evaluate_champion(champion, X, y, candidate_pred, labels, client=None):
    """Run the champion's selection model on the holdout and apply the rules.

    Returns (decision, subgroups) or raises if the champion cannot predict X.
    """
    uri = selection_model_uri(champion, client)
    model = mlflow.sklearn.load_model(uri)
    # The champion may use fewer features than the candidate (e.g. trained before
    # the features from other flights): it gets the columns it was trained on.
    # A column it needs and X lacks raises KeyError (stored-metric fallback).
    columns = list(getattr(model, "feature_names_in_", X.columns))
    champion_pred = model.predict(X[columns])
    summary, subgroups = compare_on_holdout(X, y, candidate_pred, champion_pred, labels)
    decision = decide(summary, subgroups)
    decision["champion_model_uri"] = uri
    return decision, subgroups
