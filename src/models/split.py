import pandas as pd
from sklearn.model_selection import train_test_split

DEFAULT_SPLIT_DATE = "2023-07-01"


def temporal_date_split(
    df: pd.DataFrame,
    split_date: str = DEFAULT_SPLIT_DATE,
    date_col: str = "FL_DATE",
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Divide o dataset por data explícita (treino < split_date; validação >= split_date)."""
    if date_col not in df.columns:
        raise ValueError(f"Coluna de data '{date_col}' não encontrada no DataFrame.")

    dates = pd.to_datetime(df[date_col], errors="raise")
    cutoff = pd.to_datetime(split_date)

    train_mask = dates < cutoff
    val_mask = dates >= cutoff

    if not train_mask.any():
        raise ValueError(
            f"O conjunto de treino ficou vazio com split_date={split_date}."
        )
    if not val_mask.any():
        raise ValueError(
            f"O conjunto de validação ficou vazio com split_date={split_date}."
        )

    sort_cols = (
        [date_col, "CRS_DEP_TIME"] if "CRS_DEP_TIME" in df.columns else [date_col]
    )
    train_df = df.loc[train_mask].sort_values(by=sort_cols).reset_index(drop=True)
    val_df = df.loc[val_mask].sort_values(by=sort_cols).reset_index(drop=True)

    split_info = {
        "split_strategy": "temporal_date",
        "split_cutoff_date": cutoff.strftime("%Y-%m-%d"),
        "train_start_date": dates.loc[train_mask].min().strftime("%Y-%m-%d"),
        "train_end_date": dates.loc[train_mask].max().strftime("%Y-%m-%d"),
        "val_start_date": dates.loc[val_mask].min().strftime("%Y-%m-%d"),
        "val_end_date": dates.loc[val_mask].max().strftime("%Y-%m-%d"),
    }
    return train_df, val_df, split_info


def random_split_comparison(
    df: pd.DataFrame,
    test_size: float = 0.25,
    random_state: int = 42,
    date_col: str = "FL_DATE",
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Split aleatório estratificado apenas para comparação de leakage no relatório."""
    stratify_col = df["DELAY_CLASS"] if "DELAY_CLASS" in df.columns else None
    train_df, val_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        shuffle=True,
        stratify=stratify_col,
    )
    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)

    dates = pd.to_datetime(df[date_col])
    split_info = {
        "split_strategy": "random_comparison",
        "split_cutoff_date": "none",
        "train_start_date": dates.min().strftime("%Y-%m-%d"),
        "train_end_date": dates.max().strftime("%Y-%m-%d"),
        "val_start_date": dates.min().strftime("%Y-%m-%d"),
        "val_end_date": dates.max().strftime("%Y-%m-%d"),
    }
    return train_df, val_df, split_info
