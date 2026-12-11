"""Input feature drift detection: training reference vs production windows (Issue #72).

- Numeric features: PSI over reference deciles + two-sample KS (on a stored reference sample).
- Categorical features: PSI + chi-square over the reference top-K categories (+ OTHER / MISSING),
  and the share of values never seen in training (unseen categories).

With large windows KS/chi-square p-values are ~0 even for negligible shifts, so alerts use
effect sizes (PSI, unseen share); p-values are reported for information only.

The comparison input is a DataFrame with the API input features (MODEL_FEATURES), e.g. the
logged production requests of one window, already filtered to live traffic.

CLI:
  python -m src.monitoring.drift reference [--out src/monitoring/drift_reference.json]
  python -m src.monitoring.drift compare --current window.parquet [--reference ...] [--out report.json]
  python -m src.monitoring.drift backtest     # monthly windows after SPLIT_DATE vs training reference
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

NUMERIC_FEATURES = ["CRS_DEP_TIME", "DISTANCE"]
# MONTH is left out on purpose: a monthly window always "drifts" in month by design.
CATEGORICAL_FEATURES = [
    "OP_UNIQUE_CARRIER",
    "ORIGIN_AIRPORT_ID",
    "DEST_AIRPORT_ID",
    "TAIL_NUM",
    "OP_CARRIER_FL_NUM",
    "DAY_OF_WEEK",
]

PSI_WARN, PSI_ALERT = 0.1, 0.25
UNSEEN_WARN, UNSEEN_ALERT = 0.05, 0.15
MIN_WINDOW_SIZE = 500
TOP_K = 50
N_BINS = 10
KS_SAMPLE_SIZE = 5000
EPS = 1e-4
OTHER, MISSING = "__OTHER__", "__MISSING__"
STATUS_ORDER = ["ok", "warn", "alert"]
SUMMARY_COLUMNS = [
    "type",
    "psi",
    "ks_statistic",
    "unseen_share",
    "missing_share",
    "status",
]

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = PROJECT_ROOT / "data" / "processed" / "bts.parquet"
# Inside src/ so the reference ships in the inference image used by the drift job.
DEFAULT_REFERENCE = PROJECT_ROOT / "src" / "monitoring" / "drift_reference.json"
DEFAULT_SPLIT_DATE = "2023-07-01"


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Monitored columns from raw API/BTS inputs (FL_DATE ISO or BTS format)."""
    out = pd.DataFrame(index=df.index)
    for col in NUMERIC_FEATURES:
        out[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
    for col in CATEGORICAL_FEATURES:
        if col == "DAY_OF_WEEK":
            dates = pd.to_datetime(df["FL_DATE"], format="mixed", errors="coerce")
            values = dates.dt.day_of_week + 1
        else:
            values = df[col]
        out[col] = _as_category(values)
    return out


def _as_category(s: pd.Series) -> pd.Series:
    # Same text form as the pipeline encoders: 10135 and 10135.0 are both "10135".
    if pd.api.types.is_numeric_dtype(s):
        s = s.astype("Int64")
    return s.astype("string").str.strip().str.upper()


def _psi(expected: np.ndarray, actual: np.ndarray) -> float:
    e = np.clip(expected, EPS, None)
    a = np.clip(actual, EPS, None)
    return float(np.sum((a - e) * np.log(a / e)))


def _bin_shares(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    counts = np.bincount(
        np.searchsorted(edges, values, side="right"), minlength=len(edges) + 1
    )
    return counts / max(counts.sum(), 1)


def build_reference(df: pd.DataFrame, random_state: int = 42) -> dict:
    """Distributions of the training data, stored once and reused for every window."""
    data = prepare(df)
    rng = np.random.default_rng(random_state)
    reference = {"n": len(data), "numeric": {}, "categorical": {}}
    for col in NUMERIC_FEATURES:
        values = data[col].dropna().to_numpy()
        edges = np.unique(np.quantile(values, np.linspace(0, 1, N_BINS + 1)[1:-1]))
        sample = rng.choice(
            values, size=min(KS_SAMPLE_SIZE, len(values)), replace=False
        )
        reference["numeric"][col] = {
            "edges": edges.tolist(),
            "proportions": _bin_shares(values, edges).tolist(),
            "sample": np.round(sample, 3).tolist(),
        }
    for col in CATEGORICAL_FEATURES:
        values = data[col].fillna(MISSING)
        freq = values.value_counts(normalize=True)
        buckets = {cat: float(freq[cat]) for cat in freq.index[:TOP_K]}
        buckets[OTHER] = max(0.0, 1 - sum(buckets.values()))
        reference["categorical"][col] = {
            "buckets": buckets,
            "vocabulary": sorted(set(values) - {MISSING}),
        }
    return reference


def _status(value: float, warn: float, alert: float) -> str:
    return "alert" if value > alert else "warn" if value > warn else "ok"


def _worst(statuses) -> str:
    return max(statuses, key=STATUS_ORDER.index)


def compare(reference: dict, df: pd.DataFrame) -> dict:
    """Drift of one window against the reference; overall status is the worst feature status."""
    data = prepare(df)
    report = {"n": len(data), "features": {}}
    if len(data) < MIN_WINDOW_SIZE:
        report["status"] = "insufficient_data"
        return report

    for col, ref in reference["numeric"].items():
        values = data[col].dropna().to_numpy()
        psi = _psi(
            np.asarray(ref["proportions"]),
            _bin_shares(values, np.asarray(ref["edges"])),
        )
        ks = stats.ks_2samp(ref["sample"], values) if len(values) else None
        report["features"][col] = {
            "type": "numeric",
            "psi": psi,
            "ks_statistic": float(ks.statistic) if ks else None,
            "ks_pvalue": float(ks.pvalue) if ks else None,
            "missing_share": float(data[col].isna().mean()),
            "status": _status(psi, PSI_WARN, PSI_ALERT),
        }

    for col, ref in reference["categorical"].items():
        values = data[col].fillna(MISSING)
        buckets = ref["buckets"]
        mapped = values.where(values.isin(list(buckets)) | (values == MISSING), OTHER)
        categories = list(buckets) + ([MISSING] if (mapped == MISSING).any() else [])
        observed = mapped.value_counts().reindex(categories, fill_value=0).to_numpy()
        expected = np.array([buckets.get(c, 0.0) for c in categories])
        psi = _psi(expected, observed / observed.sum())
        expected_counts = np.clip(expected, EPS, None)
        expected_counts = expected_counts / expected_counts.sum() * observed.sum()
        chi2 = stats.chisquare(observed, expected_counts)
        present = values[values != MISSING]
        unseen = (
            float((~present.isin(ref["vocabulary"])).mean()) if len(present) else 0.0
        )
        report["features"][col] = {
            "type": "categorical",
            "psi": psi,
            "chi2_statistic": float(chi2.statistic),
            "chi2_pvalue": float(chi2.pvalue),
            "unseen_share": unseen,
            "missing_share": float((values == MISSING).mean()),
            "status": _worst(
                [
                    _status(psi, PSI_WARN, PSI_ALERT),
                    _status(unseen, UNSEEN_WARN, UNSEEN_ALERT),
                ]
            ),
        }

    report["status"] = _worst(f["status"] for f in report["features"].values())
    return report


def summary_table(report: dict) -> pd.DataFrame:
    return pd.DataFrame(report["features"]).T.reindex(columns=SUMMARY_COLUMNS)


def save_reference(reference: dict, path: Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(reference))


def load_reference(path: Path) -> dict:
    return json.loads(Path(path).read_text())


def _read_table(path: Path) -> pd.DataFrame:
    path = Path(path)
    return pd.read_csv(path) if path.suffix.lower() == ".csv" else pd.read_parquet(path)


def _split_by_date(df: pd.DataFrame, split_date: str):
    dates = pd.to_datetime(df["FL_DATE"], format="mixed")
    before = dates < pd.Timestamp(split_date)
    return df[before], df[~before], dates[~before]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    ref_cmd = sub.add_parser(
        "reference", help="build the reference from the training window"
    )
    ref_cmd.add_argument("--data", default=DEFAULT_DATA)
    ref_cmd.add_argument("--split-date", default=DEFAULT_SPLIT_DATE)
    ref_cmd.add_argument("--out", default=DEFAULT_REFERENCE)
    cmp_cmd = sub.add_parser(
        "compare", help="compare one window (csv/parquet) to the reference"
    )
    cmp_cmd.add_argument("--current", required=True)
    cmp_cmd.add_argument("--reference", default=DEFAULT_REFERENCE)
    cmp_cmd.add_argument("--out")
    bt_cmd = sub.add_parser("backtest", help="monthly windows after the split date")
    bt_cmd.add_argument("--data", default=DEFAULT_DATA)
    bt_cmd.add_argument("--split-date", default=DEFAULT_SPLIT_DATE)
    args = parser.parse_args(argv)

    if args.command == "reference":
        train, _, _ = _split_by_date(_read_table(args.data), args.split_date)
        save_reference(build_reference(train), args.out)
        print(
            f"Referência ({len(train)} voos < {args.split_date}) guardada em {args.out}"
        )
    elif args.command == "compare":
        report = compare(load_reference(args.reference), _read_table(args.current))
        print(f"status: {report['status']} (n={report['n']})")
        if report["features"]:
            print(summary_table(report).to_string())
        if args.out:
            Path(args.out).write_text(json.dumps(report, indent=2))
    else:
        train, future, dates = _split_by_date(_read_table(args.data), args.split_date)
        reference = build_reference(train)
        rows = []
        for month, window in future.groupby(dates.dt.to_period("M")):
            report = compare(reference, window)
            for col, result in report["features"].items():
                rows.append({"month": str(month), "feature": col, **result})
        table = pd.DataFrame(rows)
        with pd.option_context("display.width", 200, "display.max_rows", None):
            for value in ("psi", "ks_statistic", "unseen_share", "status"):
                print(f"\n== {value}")
                print(table.pivot(index="feature", columns="month", values=value))


if __name__ == "__main__":
    main()
