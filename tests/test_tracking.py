"""Funções de registo complementar no MLflow (Issue #62)."""

import hashlib

import numpy as np
import pandas as pd
import pytest

from src.models import tracking
from src.models.model_factory import build_pipeline


def test_file_md5_matches_hashlib(tmp_path):
    path = tmp_path / "data.bin"
    content = b"voos" * 500_000  # maior que um bloco de leitura
    path.write_bytes(content)
    assert tracking.file_md5(path, chunk_size=1024) == hashlib.md5(content).hexdigest()


def test_git_commit_prefers_github_sha(monkeypatch):
    monkeypatch.setenv("GITHUB_SHA", "abc123")
    assert tracking.git_commit() == "abc123"


def test_git_commit_without_env_never_empty(monkeypatch):
    monkeypatch.delenv("GITHUB_SHA", raising=False)
    monkeypatch.delenv("GIT_COMMIT", raising=False)
    assert tracking.git_commit()


def test_class_distribution_counts_and_shares():
    y = pd.Series([0, 0, 0, 1, 2, 0])
    metrics = tracking.class_distribution(y, "train")
    assert metrics["train_rows"] == 6
    assert metrics["train_class_count_0"] == 4
    assert metrics["train_class_share_1"] == pytest.approx(1 / 6)
    shares = [v for k, v in metrics.items() if "_share_" in k]
    assert sum(shares) == pytest.approx(1.0)


def test_subgroup_metrics_per_group():
    groups = pd.Series(["AA", "AA", "AA", "WN"], name="OP_UNIQUE_CARRIER")
    y_true = [0, 1, 2, 0]
    y_pred = [0, 1, 0, 1]
    table = tracking.subgroup_metrics(groups, y_true, y_pred, labels=[0, 1, 2])

    assert list(table["OP_UNIQUE_CARRIER"]) == ["AA", "WN"]  # maior grupo primeiro
    aa = table.iloc[0]
    assert aa["n_flights"] == 3
    assert aa["share_of_test"] == pytest.approx(0.75)
    assert aa["accuracy"] == pytest.approx(2 / 3)
    # F1 por classe: 0 -> 2/3 (o voo da classe 2 também foi previsto como 0),
    # 1 -> 1, 2 -> 0 (nunca prevista): macro = (2/3 + 1 + 0) / 3 = 5/9
    assert aa["f1_macro"] == pytest.approx(5 / 9)
    assert aa["true_share_2"] == pytest.approx(1 / 3)
    assert aa["pred_share_0"] == pytest.approx(2 / 3)
    assert table.iloc[1]["accuracy"] == 0


def test_subgroup_metrics_ignores_index_alignment():
    """X_test pode vir com índice não sequencial; as previsões são posicionais."""
    groups = pd.Series(["AA", "WN"], index=[10, 20], name="OP_UNIQUE_CARRIER")
    y_true = pd.Series([0, 1], index=[10, 20])
    table = tracking.subgroup_metrics(groups, y_true, np.array([0, 1]), labels=[0, 1])
    assert (table["accuracy"] == 1).all()


def test_preprocessed_feature_names_match_model_input():
    rng = np.random.default_rng(0)
    n = 300
    X = pd.DataFrame(
        {
            "FL_DATE": pd.date_range("2022-01-01", periods=n).strftime("%Y-%m-%d"),
            "CRS_DEP_TIME": rng.integers(0, 2359, n).astype("float32"),
            "DISTANCE": rng.uniform(100, 3000, n),
            "OP_UNIQUE_CARRIER": rng.choice(["AA", "WN"], n),
            "TAIL_NUM": rng.choice(["N1", "N2"], n),
            "ORIGIN_AIRPORT_ID": rng.choice([1, 2], n),
            "DEST_AIRPORT_ID": rng.choice([1, 2], n),
            "OP_CARRIER_FL_NUM": rng.integers(1, 9, n),
        }
    )
    y = rng.choice([0, 1, 2], n)
    pipeline = build_pipeline("logistic_regression", {"max_iter": 50}).fit(X, y)

    names = tracking.preprocessed_feature_names(pipeline)
    assert len(names) == pipeline.named_steps["classifier"].n_features_in_
    assert "cat_onehot__OP_UNIQUE_CARRIER_AA" in names
    assert any(name.startswith("cat_target__TAIL_NUM") for name in names)


def test_confusion_matrix_figure_uses_class_names():
    fig = tracking.confusion_matrix_figure([0, 1, 2, 0], [0, 1, 1, 0], [0, 1, 2])
    try:
        ticks = [t.get_text() for t in fig.axes[0].get_xticklabels()]
        assert ticks == ["on_time", "moderate_delay", "severe_delay"]
    finally:
        tracking.plt.close(fig)
