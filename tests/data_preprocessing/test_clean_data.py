import numpy as np
import pandas as pd

from src.data.calendar_features import derive_calendar_features
from src.data.clean_data import (
    clean_data,
    filter_flights,
    handle_missing_values,
    high_card_categorical,
    low_card_categorical,
    numeric_features,
    preprocessor,
)


def test_filter_flights_removes_forbidden_columns_and_unwanted_airports(
    dummy_data, dummy_config
):
    """Garante que colunas proibidas caem e o filtro de aeroportos é aplicado rigorosamente."""
    cleaned_df = filter_flights(dummy_data, dummy_config)

    assert (
        "CANCELLED" not in cleaned_df.columns
    ), "Fuga de informação: CANCELLED não removida."
    assert (
        "DIVERTED" not in cleaned_df.columns
    ), "Fuga de informação: DIVERTED não removida."
    assert (
        9999 not in cleaned_df["DEST_AIRPORT_ID"].values
    ), "Filtro de aeroportos falhou."


def test_handle_missing_values_drops_rows(dummy_data):
    """Valida se o dropna apaga estritamente as linhas com NaNs."""
    initial_rows = len(dummy_data)

    cleaned_df = handle_missing_values(dummy_data)

    assert len(cleaned_df) < initial_rows, "Linhas com NaNs não foram apagadas."
    assert (
        cleaned_df.isna().sum().sum() == 0
    ), "Ainda restam valores nulos no DataFrame."


def test_missing_outcomes_of_other_flights_do_not_drop_the_flight(dummy_data):
    """Columns in remove_after_features may be missing (e.g. LATE_AIRCRAFT_DELAY)."""
    data = dummy_data.drop(columns=["DISTANCE", "TAIL_NUM"]).assign(
        LATE_AIRCRAFT_DELAY=np.nan
    )
    config = {"schema": {"columns": {"remove_after_features": ["LATE_AIRCRAFT_DELAY"]}}}

    cleaned = clean_data(data, config)

    assert len(cleaned) == len(data)
    assert len(handle_missing_values(data)) == 0


def test_preprocessor_handles_missing_values_and_unknown_categories(dummy_data):
    """
    Testa o Transformer simulando a vida real (Fit no Treino, Transform no Teste).
    Garante que transportadoras desconhecidas (XX) e NaNs são tratados sem rebentar.
    """
    df = dummy_data.copy()
    if "FL_DATE" not in df.columns:
        df["FL_DATE"] = pd.to_datetime(
            dict(year=df["YEAR"], month=df["MONTH"], day=df["DAY_OF_MONTH"])
        ).dt.strftime("%Y-%m-%d")
    df = derive_calendar_features(df)

    features = numeric_features + low_card_categorical + high_card_categorical

    # 1. Separar Treino (linhas 0 a 10) e Teste (linha 11)
    X_train = df.iloc[:-1][features]
    X_test = df.iloc[[-1]][features]
    # TargetEncoder (cv=5) exige y no fit com pelo menos 5 exemplos por classe
    y_train = np.array([i % 2 for i in range(len(X_train))])

    # 2. FIT apenas no Treino (O modelo aprende APENAS as categorias AA, DL e UA)
    preprocessor.fit(X_train, y_train)

    # 3. TRANSFORM no Teste (O modelo tenta prever a linha com 'XX')
    X_transformed = preprocessor.transform(X_test)

    # Assert
    assert isinstance(
        X_transformed, np.ndarray
    ), "O output tem de ser Numpy Array (sparse_output=False)."
    assert (
        np.isnan(X_transformed).sum() == 0
    ), "Os Imputers falharam a preencher os NaNs!"

    # 9 Numéricas (2 base + 7 derivadas de FL_DATE) + 3 OneHot (AA, DL, UA) + 4 TargetEncoder = 16 Colunas
    assert (
        X_transformed.shape[1] == 16
    ), f"O número final de features após encoding está incorreto: {X_transformed.shape[1]}."


def test_clean_data_empty_dataframe_does_not_crash(dummy_config):
    """Garante que se todos os voos forem filtrados, o pipeline não rebenta."""
    empty_df = pd.DataFrame(
        columns=["YEAR", "CANCELLED", "DIVERTED", "DEST_AIRPORT_ID", "ARR_DELAY"]
    )

    cleaned_df = clean_data(empty_df, dummy_config)

    assert cleaned_df.empty, "O pipeline deveria devolver um DataFrame vazio."
    assert (
        "CANCELLED" not in cleaned_df.columns
    ), "As colunas proibidas não foram apagadas no DF vazio."
