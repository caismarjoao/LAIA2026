import numpy as np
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


def temporal_date_split_sampled(
    df: pd.DataFrame,
    split_date: str = DEFAULT_SPLIT_DATE,
    train_fraction: float = 1.0,
    random_state=None,
    date_col: str = "FL_DATE",
) -> tuple[pd.DataFrame, pd.DataFrame, dict, int]:
    """temporal_date_split seguido de train_df.sample(frac=train_fraction), sem cópias.

    Mesmo resultado (as mesmas linhas, pela mesma ordem, com o mesmo índice),
    mas só ordena POSIÇÕES e copia apenas as linhas escolhidas: o
    temporal_date_split copia o treino inteiro várias vezes (loc, sort_values,
    reset_index) com a tabela completa ainda em memória, o que com 13M voos e
    as features de outros voos esgota a memória da VM.

    Devolve (train_df amostrado, val_df, split_info, n_train antes da amostra).
    """
    if date_col not in df.columns:
        raise ValueError(f"Coluna de data '{date_col}' não encontrada no DataFrame.")

    dates = pd.to_datetime(df[date_col], errors="raise")
    cutoff = pd.to_datetime(split_date)
    train_mask = (dates < cutoff).to_numpy()
    val_mask = (dates >= cutoff).to_numpy()
    if not train_mask.any():
        raise ValueError(
            f"O conjunto de treino ficou vazio com split_date={split_date}."
        )
    if not val_mask.any():
        raise ValueError(
            f"O conjunto de validação ficou vazio com split_date={split_date}."
        )

    # Ordem de sort_values([date_col, "CRS_DEP_TIME"]): lexsort é estável, como
    # o sort por várias colunas do pandas; NaN ficam no fim nos dois.
    day = dates.to_numpy().astype("datetime64[D]").astype(np.int64)
    keys = [day]
    if "CRS_DEP_TIME" in df.columns:
        keys.insert(0, df["CRS_DEP_TIME"].to_numpy(dtype=np.float64))

    def sorted_positions(mask):
        positions = np.flatnonzero(mask)
        return positions[np.lexsort([key[positions] for key in keys])]

    train_positions = sorted_positions(train_mask)
    val_positions = sorted_positions(val_mask)
    n_train = len(train_positions)

    # As mesmas posições que train_df.sample(frac, random_state) escolheria (com
    # frac=1 também baralha): a amostra só depende do número de linhas.
    chosen = (
        pd.Series(np.arange(n_train))
        .sample(frac=train_fraction, random_state=random_state)
        .to_numpy()
    )
    train_df = df.take(train_positions[chosen])
    train_df.index = pd.Index(chosen)
    val_df = df.take(val_positions).reset_index(drop=True)

    split_info = {
        "split_strategy": "temporal_date",
        "split_cutoff_date": cutoff.strftime("%Y-%m-%d"),
        "train_start_date": dates[train_mask].min().strftime("%Y-%m-%d"),
        "train_end_date": dates[train_mask].max().strftime("%Y-%m-%d"),
        "val_start_date": dates[val_mask].min().strftime("%Y-%m-%d"),
        "val_end_date": dates[val_mask].max().strftime("%Y-%m-%d"),
    }
    return train_df, val_df, split_info, n_train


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
