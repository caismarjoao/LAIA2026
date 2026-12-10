import pandas as pd
import pytest

from src.models.split import temporal_date_split


def test_temporal_date_split_strictly_orders_validation_after_training():
    df = pd.DataFrame(
        {
            "FL_DATE": [
                "2023-08-15",
                "2022-03-10",
                "2023-06-30",
                "2023-07-01",
                "2022-12-25",
                "2023-11-20",
            ],
            "CRS_DEP_TIME": [1400, 800, 2350, 5, 1200, 1830],
            "DELAY_CLASS": [1, 0, 2, 0, 0, 1],
        }
    )

    train_df, val_df, info = temporal_date_split(df, split_date="2023-07-01")

    assert len(train_df) == 3
    assert len(val_df) == 3

    max_train_date = pd.to_datetime(train_df["FL_DATE"]).max()
    min_val_date = pd.to_datetime(val_df["FL_DATE"]).min()

    assert min_val_date > max_train_date, (
        f"Data leakage temporal: validação começa em {min_val_date} "
        f"mas treino termina em {max_train_date}."
    )
    assert info["train_end_date"] == "2023-06-30"
    assert info["val_start_date"] == "2023-07-01"


def test_temporal_date_split_raises_if_either_partition_is_empty():
    df = pd.DataFrame(
        {
            "FL_DATE": ["2023-01-10", "2023-05-20"],
            "CRS_DEP_TIME": [900, 1500],
            "DELAY_CLASS": [0, 1],
        }
    )

    with pytest.raises(ValueError, match="vazio"):
        temporal_date_split(df, split_date="2024-01-01")

    with pytest.raises(ValueError, match="vazio"):
        temporal_date_split(df, split_date="2022-01-01")
