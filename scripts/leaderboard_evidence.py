"""Leaderboard evidence for the report (#97): tables, figures and a summary.

Inputs (see docs/leaderboard_evidence.md for how each one is produced):
  --db      copy of the prediction log (README_VM.md, section 6)
  --logged  scripts.rescore_versions logged output (versions on the same live flights)
  --raw     scripts.rescore_versions raw output (versions on every flight of a period)

Outputs: CSV tables and summary.json in --out, PNG figures in --figures.
Every metric is the leaderboard's macro-F1 (src.monitoring.performance), always
next to the always-on_time baseline on the same flights.

  python -m scripts.leaderboard_evidence --db predictions_export.db \
      --logged reports/evidence/logged_rescored.csv \
      --raw reports/evidence/raw_rescored.parquet \
      --out reports/evidence --figures docs/figures/leaderboard
"""

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.monitoring.performance import (  # noqa: E402
    BASELINE_LABEL,
    LABELS,
    classification_metrics,
)

TEST_START, TEST_END = "2023-07-01", "2024-01-01"  # holdout of the registered models
N_BOOT = 1000
SEED = 0

# Figures: one categorical slot per model version (validated palette, fixed
# order), the baseline as a reference line in the secondary text color.
COLORS = ["#257de0", "#f47230", "#00b894"]
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
MARKERS = ["o", "s", "D"]


# --------------------------------------------------------------------------- metrics
def macro_f1(y, p) -> float:
    return classification_metrics(y, p)["macro_f1"]


def baseline_f1(y) -> float:
    return classification_metrics(y, [BASELINE_LABEL] * len(y))["macro_f1"]


def _codes(values) -> np.ndarray:
    return pd.Categorical(values, categories=LABELS).codes


def _macro_f1_codes(y: np.ndarray, p: np.ndarray) -> float:
    """macro-F1 on integer codes (same definition, fast enough for the bootstrap)."""
    f1 = []
    for k in range(len(LABELS)):
        tp = np.sum((y == k) & (p == k))
        denom = np.sum(y == k) + np.sum(p == k)
        f1.append(2 * tp / denom if denom else 0.0)
    return float(np.mean(f1))


def bootstrap_ci(y, p, n_boot=N_BOOT, seed=SEED) -> tuple[float, float]:
    """95% percentile interval of macro-F1, resampling flights."""
    y, p = _codes(y), _codes(p)
    rng = np.random.default_rng(seed)
    stats = [
        _macro_f1_codes(y[i], p[i])
        for i in (rng.integers(0, len(y), len(y)) for _ in range(n_boot))
    ]
    return tuple(np.percentile(stats, [2.5, 97.5]))


def paired_diff_ci(y, a, b, n_boot=N_BOOT, seed=SEED) -> tuple[float, float, float]:
    """macro-F1(a) - macro-F1(b) on the same flights, with a paired 95% interval."""
    y, a, b = _codes(y), _codes(a), _codes(b)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        diffs.append(_macro_f1_codes(y[i], a[i]) - _macro_f1_codes(y[i], b[i]))
    return (
        _macro_f1_codes(y, a) - _macro_f1_codes(y, b),
        *np.percentile(diffs, [2.5, 97.5]),
    )


def versions(df: pd.DataFrame) -> list[str]:
    return [c.removeprefix("pred_") for c in df.columns if c.startswith("pred_")]


# --------------------------------------------------------------------- deployment
def load_log(db_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    with closing(sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)) as conn:
        preds = pd.read_sql_query(
            """SELECT request_id, instance_index, received_at, mode, model_version,
                      prediction, fl_date, crs_dep_time FROM predictions""",
            conn,
        )
        labels = pd.read_sql_query(
            "SELECT request_id, instance_index, received_at AS label_at, mode, label FROM labels",
            conn,
        )
    preds["received_at"] = pd.to_datetime(
        preds["received_at"], utc=True, format="ISO8601"
    )
    return preds, labels


def deployment_summary(preds: pd.DataFrame, labels: pd.DataFrame) -> dict:
    """What reached the API, what was logged and labelled, and whether the sandbox is stable."""
    joined = preds.merge(
        labels[["request_id", "instance_index", "label"]],
        how="left",
        on=["request_id", "instance_index"],
    )
    by_mode = {}
    for mode, g in joined.groupby(joined["mode"].fillna("none")):
        by_mode[mode] = {
            "requests": int(g["request_id"].nunique()),
            "predictions": len(g),
            "labelled": int(g["label"].notna().sum()),
            "versions": sorted(g["model_version"].unique().tolist(), key=int),
            "first": g["received_at"].min().isoformat(),
            "last": g["received_at"].max().isoformat(),
        }
    sandbox = preds[preds["mode"] == "sandbox"]
    distinct = sandbox.groupby(["model_version", "instance_index"])[
        "prediction"
    ].nunique()
    logged_ids = set(preds["request_id"])
    orphan = labels[~labels["request_id"].isin(logged_ids)]
    return {
        "by_mode": by_mode,
        "sandbox_requests_per_version": sandbox.groupby("model_version")["request_id"]
        .nunique()
        .to_dict(),
        "sandbox_flights_with_changing_prediction": int((distinct > 1).sum()),
        "labels_without_logged_prediction": {
            "deliveries": int(orphan["request_id"].nunique()),
            "flights": len(orphan),
        },
    }


def live_rounds(
    preds: pd.DataFrame, labels: pd.DataFrame, logged: pd.DataFrame
) -> pd.DataFrame:
    """One row per live request: departure window, served version, metrics when labelled."""
    live = preds[preds["mode"] == "live"].copy()
    dep = live["crs_dep_time"].astype(int)
    live["departure"] = pd.to_datetime(live["fl_date"]) + pd.to_timedelta(
        dep // 100 * 60 + dep % 100, unit="min"
    )
    labelled = set(labels["request_id"])
    rows = []
    for rid, g in live.groupby("request_id"):
        row = {
            "request_id": rid,
            "received_at": g["received_at"].min(),
            "departure_from": g["departure"].min(),
            "departure_to": g["departure"].max(),
            "served_version": g["model_version"].iloc[0],
            "flights": len(g),
            "labelled": rid in labelled,
        }
        lg = logged[logged["request_id"] == rid]
        if len(lg):
            row["on_time_share_true"] = (lg["label"] == BASELINE_LABEL).mean()
            row["on_time_share_predicted"] = (lg["prediction"] == BASELINE_LABEL).mean()
            row["baseline_macro_f1"] = baseline_f1(lg["label"])
            row["served_macro_f1"] = macro_f1(lg["label"], lg["prediction"])
            for v in versions(logged):
                row[f"macro_f1_{v}"] = macro_f1(lg["label"], lg[f"pred_{v}"])
        rows.append(row)
    out = pd.DataFrame(rows).sort_values("departure_from").reset_index(drop=True)
    gaps = out["departure_from"].shift(-1) - out["departure_to"]
    out["gap_to_next_round_min"] = gaps.dt.total_seconds() / 60
    return out


# ---------------------------------------------------------------- same flights
def same_flights(logged: pd.DataFrame) -> pd.DataFrame:
    """Every version on the same flights: live (labelled) and the sandbox flights once."""
    sandbox = logged[logged["mode"] == "sandbox"].drop_duplicates("instance_index")
    rows = []
    for mode, g in (("live", logged[logged["mode"] == "live"]), ("sandbox", sandbox)):
        for v in versions(logged):
            lo, hi = bootstrap_ci(g["label"], g[f"pred_{v}"])
            pred_share = g[f"pred_{v}"].value_counts(normalize=True)
            rows.append(
                {
                    "mode": mode,
                    "version": v,
                    "flights": len(g),
                    "macro_f1": macro_f1(g["label"], g[f"pred_{v}"]),
                    "ci_low": lo,
                    "ci_high": hi,
                    "baseline_macro_f1": baseline_f1(g["label"]),
                    **{f"predicted_{c}": pred_share.get(c, 0.0) for c in LABELS},
                    **{f"true_{c}": (g["label"] == c).mean() for c in LABELS},
                }
            )
    return pd.DataFrame(rows)


def paired_differences(
    logged: pd.DataFrame, pairs: list[tuple[str, str]]
) -> pd.DataFrame:
    live = logged[logged["mode"] == "live"]
    rows = []
    for a, b in pairs:
        d, lo, hi = paired_diff_ci(live["label"], live[f"pred_{a}"], live[f"pred_{b}"])
        rows.append({"a": a, "b": b, "diff": d, "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)


# --------------------------------------------------------------- out of time
def encode(raw: pd.DataFrame) -> pd.DataFrame:
    """Labels and predictions as class codes (millions of flights: string metrics are slow)."""
    out = raw.copy()
    for col in ["label"] + [f"pred_{v}" for v in versions(raw)]:
        out[col] = _codes(out[col]).astype(np.int8)
    return out


def _metrics_codes(g: pd.DataFrame, vs: list[str]) -> dict:
    y = g["label"].to_numpy()
    on_time = LABELS.index(BASELINE_LABEL)
    return {
        "flights": len(g),
        "on_time_share": float(np.mean(y == on_time)),
        "baseline_macro_f1": _macro_f1_codes(y, np.full(len(y), on_time)),
        **{f"macro_f1_{v}": _macro_f1_codes(y, g[f"pred_{v}"].to_numpy()) for v in vs},
    }


def daily(
    coded: pd.DataFrame, dep_from: int | None = None, dep_to: int | None = None
) -> pd.DataFrame:
    """macro-F1 of every version per day (optionally only departures in [dep_from, dep_to]).

    `coded` is the output of encode().
    """
    df = coded
    if dep_from is not None:
        df = coded[
            (coded["CRS_DEP_TIME"] >= dep_from) & (coded["CRS_DEP_TIME"] <= dep_to)
        ]
    vs = versions(coded)
    out = pd.DataFrame(
        [{"FL_DATE": day, **_metrics_codes(g, vs)} for day, g in df.groupby("FL_DATE")]
    )
    out["FL_DATE"] = pd.to_datetime(out["FL_DATE"])
    return out


def pooled(coded: pd.DataFrame) -> pd.DataFrame:
    """macro-F1 over whole periods: the holdout (as in the registry) and each later year."""
    dates = coded["FL_DATE"]
    periods = {"test 2023-07..12": (dates >= TEST_START) & (dates < TEST_END)}
    for year in sorted({d[:4] for d in dates.unique() if d >= TEST_END}):
        periods[year] = dates.str.startswith(year)
    vs = versions(coded)
    return pd.DataFrame(
        [
            {"period": name, **_metrics_codes(coded[mask], vs)}
            for name, mask in periods.items()
        ]
    )


def window_check(
    raw: pd.DataFrame, day: str, dep_from: int, dep_to: int
) -> pd.DataFrame:
    """Where a day's value falls among the test days, for the same departure window."""
    d = daily(raw, dep_from, dep_to)
    test = d[(d["FL_DATE"] >= TEST_START) & (d["FL_DATE"] < TEST_END)]
    value = d[d["FL_DATE"] == pd.Timestamp(day)].iloc[0]
    rows = []
    for v in versions(raw):
        col = f"macro_f1_{v}"
        rows.append(
            {
                "version": v,
                "day": day,
                "window": f"{dep_from:04d}-{dep_to:04d}",
                "value": value[col],
                "test_days": len(test),
                "test_mean": test[col].mean(),
                "test_sd": test[col].std(),
                "test_p05": test[col].quantile(0.05),
                "test_p95": test[col].quantile(0.95),
                "share_of_test_days_below": (test[col] < value[col]).mean(),
            }
        )
    return pd.DataFrame(rows), d


# --------------------------------------------------------------------- figures
def _style(ax, ylabel="macro-F1"):
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#bdbdbd")
    ax.tick_params(colors=TEXT_2, labelsize=9, length=0)
    ax.set_ylabel(ylabel, color=TEXT_2, fontsize=9)


def _title(fig, title, subtitle):
    fig.text(0.01, 0.97, title, fontsize=12, color=TEXT, weight="bold", va="top")
    fig.text(0.01, 0.905, subtitle, fontsize=9, color=TEXT_2, va="top")


def plot_live_rounds(rounds: pd.DataFrame, vs: list[str], path: Path):
    r = rounds[rounds["labelled"] & rounds["served_macro_f1"].notna()].reset_index(
        drop=True
    )
    x = np.arange(len(r))
    fig, ax = plt.subplots(figsize=(8, 4.2))
    fig.subplots_adjust(top=0.78, bottom=0.2, left=0.09, right=0.86)
    ax.plot(
        x, r["baseline_macro_f1"], color=TEXT_2, linestyle=(0, (6, 4)), linewidth=1.5
    )
    ax.text(
        x[-1] + 0.12,
        r["baseline_macro_f1"].iloc[-1],
        "always on_time",
        color=TEXT_2,
        fontsize=8.5,
        va="center",
    )
    for i, v in enumerate(vs):
        y = r[f"macro_f1_{v}"]
        ax.plot(
            x,
            y,
            color=COLORS[i],
            linewidth=2,
            marker=MARKERS[i],
            markersize=7,
            markeredgecolor="white",
            markeredgewidth=1.5,
            label=v,
            zorder=3,
        )
        ax.text(x[-1] + 0.12, y.iloc[-1], v, color=TEXT, fontsize=8.5, va="center")
    served = [vs.index(f"v{s}") if f"v{s}" in vs else None for s in r["served_version"]]
    for xi, si, yi in zip(x, served, r["served_macro_f1"], strict=True):
        if si is not None:
            ax.scatter(
                xi,
                yi,
                s=170,
                facecolors="none",
                edgecolors=TEXT,
                linewidths=1.2,
                zorder=4,
            )
    ax.set_xticks(
        x,
        [
            f"{a:%H:%M}–{b:%H:%M}"
            for a, b in zip(r["departure_from"], r["departure_to"], strict=True)
        ],
        fontsize=8.5,
    )
    ax.set_xlabel(
        "scheduled departures of the round (29 Feb 2024, local time)",
        color=TEXT_2,
        fontsize=9,
    )
    ax.set_xlim(-0.4, len(r) - 0.4)
    _style(ax)
    _title(
        fig,
        "Live macro-F1 per leaderboard round",
        "Every version re-scored on the same flights of each labelled round; "
        "the ring marks the version that was serving.",
    )
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_same_flights(table: pd.DataFrame, path: Path):
    modes = [
        ("live", "Live: 6 labelled rounds"),
        ("sandbox", "Sandbox: the fixed flights"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.4), sharey=True)
    fig.subplots_adjust(top=0.7, bottom=0.17, left=0.09, right=0.98, wspace=0.12)
    for ax, (mode, name) in zip(axes, modes, strict=True):
        t = table[table["mode"] == mode].reset_index(drop=True)
        for i, row in t.iterrows():
            ax.errorbar(
                i,
                row["macro_f1"],
                yerr=[
                    [row["macro_f1"] - row["ci_low"]],
                    [row["ci_high"] - row["macro_f1"]],
                ],
                fmt=MARKERS[i],
                color=COLORS[i],
                markersize=8,
                capsize=0,
                elinewidth=2,
                markeredgecolor="white",
                markeredgewidth=1.5,
            )
            ax.text(
                i + 0.12,
                row["macro_f1"],
                f"{row['macro_f1']:.3f}",
                color=TEXT,
                fontsize=8.5,
                va="center",
            )
        base = t["baseline_macro_f1"].iloc[0]
        ax.axhline(base, color=TEXT_2, linestyle=(0, (6, 4)), linewidth=1.5, zorder=0)
        ax.text(
            len(t) + 0.35,
            base + 0.003,
            f"always on_time\n{base:.3f}",
            color=TEXT_2,
            fontsize=8,
            ha="right",
            va="bottom",
        )
        ax.set_xticks(range(len(t)), t["version"], fontsize=9)
        ax.set_xlim(-0.5, len(t) + 0.4)
        ax.set_title(
            f"{name} ({t['flights'].iloc[0]:,} flights)",
            fontsize=9.5,
            color=TEXT,
            loc="left",
        )
        _style(ax, "macro-F1" if mode == "live" else "")
    _title(
        fig,
        "Model versions on the same flights",
        "Point = macro-F1, bar = 95% bootstrap interval over flights.",
    )
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_daily(days: pd.DataFrame, version: str, marks: dict, path: Path):
    d = days.set_index("FL_DATE").sort_index()
    col = f"macro_f1_{version}"
    fig, ax = plt.subplots(figsize=(8, 3.8))
    fig.subplots_adjust(top=0.76, bottom=0.12, left=0.09, right=0.98)
    ax.axvspan(
        pd.Timestamp(TEST_START),
        pd.Timestamp(TEST_END),
        color="#257de0",
        alpha=0.07,
        linewidth=0,
    )
    ax.text(
        pd.Timestamp(TEST_START) + pd.Timedelta(days=4),
        0.53,
        "test period of the model",
        color=TEXT_2,
        fontsize=8.5,
    )
    ax.text(
        pd.Timestamp(TEST_END) + pd.Timedelta(days=4),
        0.53,
        "2024: never used in training or selection",
        color=TEXT_2,
        fontsize=8.5,
    )
    ax.scatter(d.index, d[col], s=6, color=COLORS[1], alpha=0.35, linewidths=0)
    ax.plot(
        d.index, d[col].rolling(7, center=True).mean(), color=COLORS[1], linewidth=2
    )
    ax.plot(
        d.index,
        d["baseline_macro_f1"].rolling(7, center=True).mean(),
        color=TEXT_2,
        linestyle=(0, (6, 4)),
        linewidth=1.5,
    )
    ax.text(
        d.index[-1],
        d["baseline_macro_f1"].iloc[-30:].mean() - 0.025,
        "always on_time",
        color=TEXT_2,
        fontsize=8.5,
        ha="right",
    )
    offsets = [(-42, 36), (34, 44)]
    for (label, day), offset in zip(marks.items(), offsets, strict=False):
        t = pd.Timestamp(day)
        ax.scatter(
            t,
            d.loc[t, col],
            s=60,
            color=COLORS[1],
            edgecolors=TEXT,
            linewidths=1.2,
            zorder=4,
        )
        ax.annotate(
            f"{label} day\n{d.loc[t, col]:.3f}",
            (t, d.loc[t, col]),
            xytext=offset,
            textcoords="offset points",
            ha="center",
            fontsize=8,
            color=TEXT,
            arrowprops={"arrowstyle": "-", "color": TEXT_2, "lw": 0.8},
        )
    ax.set_ylim(0.2, 0.56)
    _style(ax)
    _title(
        fig,
        f"Daily macro-F1 of the champion ({version}) on every BTS flight",
        "Dots = one day (all departures), line = 7-day mean. The sandbox and live days "
        "are marked.",
    )
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_window(window_days: pd.DataFrame, check: pd.Series, path: Path):
    test = window_days[
        (window_days["FL_DATE"] >= TEST_START) & (window_days["FL_DATE"] < TEST_END)
    ]
    col = f"macro_f1_{check['version']}"
    fig, ax = plt.subplots(figsize=(8, 3.4))
    fig.subplots_adjust(top=0.74, bottom=0.16, left=0.09, right=0.98)
    ax.hist(
        test[col], bins=30, color=COLORS[1], alpha=0.85, edgecolor="white", linewidth=1
    )
    ax.axvline(check["value"], color=TEXT, linewidth=1.5, linestyle=(0, (6, 4)))
    ax.text(
        check["value"] - 0.004,
        ax.get_ylim()[1] * 0.92,
        f"labelled live rounds ({check['day']}): {check['value']:.3f}\n"
        f"{check['share_of_test_days_below']:.0%} of test days are lower",
        color=TEXT,
        fontsize=8.5,
        ha="right",
        va="top",
    )
    ax.set_xlabel(
        "macro-F1 of one day, departures "
        f"{check['window'][:2]}:{check['window'][2:4]}–"
        f"{check['window'][5:7]}:{check['window'][7:]}",
        color=TEXT_2,
        fontsize=9,
    )
    _style(ax, "test days")
    _title(
        fig,
        f"Is the live value unusual? ({check['version']}, same hours, "
        f"{int(check['test_days'])} test days)",
        "Distribution over the test days (Jul–Dec 2023) of macro-F1 in the departure "
        "window of the labelled live rounds.",
    )
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------------ main
def _live_window(rounds: pd.DataFrame) -> tuple[str, int, int]:
    r = rounds[rounds["labelled"] & rounds["served_macro_f1"].notna()]
    start, end = r["departure_from"].min(), r["departure_to"].max()
    if start.date() != end.date():
        raise ValueError("labelled live rounds span more than one day")
    return (
        str(start.date()),
        start.hour * 100 + start.minute,
        end.hour * 100 + end.minute,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--logged", type=Path, required=True)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument(
        "--champion", default="v20", help="version shown in the daily plots"
    )
    parser.add_argument("--out", type=Path, default=Path("reports/evidence"))
    parser.add_argument(
        "--figures", type=Path, default=Path("docs/figures/leaderboard")
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    args.figures.mkdir(parents=True, exist_ok=True)

    preds, labels = load_log(args.db)
    logged = pd.read_csv(args.logged)
    raw = encode(pd.read_parquet(args.raw))
    vs = versions(logged)

    summary = {"deployment": deployment_summary(preds, labels)}
    rounds = live_rounds(preds, labels, logged)
    same = same_flights(logged)
    champion = args.champion
    pairs = [(v, champion) for v in vs if v != champion]
    diffs = paired_differences(logged, pairs)
    periods = pooled(raw)
    day, dep_from, dep_to = _live_window(rounds)
    check, window_days = window_check(raw, day, dep_from, dep_to)
    sandbox_day = str(preds.loc[preds["mode"] == "sandbox", "fl_date"].mode().iloc[0])
    sandbox_dep = preds.loc[preds["mode"] == "sandbox", "crs_dep_time"].astype(int)
    sandbox_check, _ = window_check(
        raw, sandbox_day, sandbox_dep.min(), sandbox_dep.max()
    )
    days = daily(raw)

    for name, table in {
        "live_rounds": rounds,
        "same_flights": same,
        "paired_differences": diffs,
        "pooled_periods": periods,
        "live_window_check": check,
        "sandbox_window_check": sandbox_check,
        "daily": days,
    }.items():
        table.to_csv(args.out / f"{name}.csv", index=False)
    summary["live_window"] = {"day": day, "departures": [dep_from, dep_to]}
    summary["sandbox_window"] = {
        "day": sandbox_day,
        "departures": [int(sandbox_dep.min()), int(sandbox_dep.max())],
    }
    summary["daily_vs_on_time_share_corr"] = {
        v: float(days[f"macro_f1_{v}"].corr(days["on_time_share"]))
        for v in versions(raw)
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))

    plot_live_rounds(rounds, vs, args.figures / "live_rounds.png")
    plot_same_flights(same, args.figures / "same_flights.png")
    plot_daily(
        days,
        champion,
        {"sandbox": sandbox_day, "live": day},
        args.figures / "daily_macro_f1.png",
    )
    plot_window(
        window_days,
        check[check["version"] == champion].iloc[0],
        args.figures / "live_window_check.png",
    )
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(same.round(3).to_string(index=False))
        print(diffs.round(4).to_string(index=False))
        print(periods.round(4).to_string(index=False))
        print(check.round(3).to_string(index=False))
        print(sandbox_check.round(3).to_string(index=False))
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
