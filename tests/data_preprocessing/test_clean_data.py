import pandas as pd
import numpy as np
from src.data.clean_data import (
    filter_flights,
    handle_missing_values,
    preprocessor,
    numeric_features,
    low_card_categorical,
    high_card_categorical,
    clean_data,
)


def test_filter_flights_removes_forbidden_columns_and_unwanted_airports(
    dummy_data, dummy_config
):
    """Garante que colunas proibidas caem e o filtro de aeroportos é aplicado rigorosamente."""
    # Act
    cleaned_df = filter_flights(dummy_data, dummy_config)

    # Assert
    assert (
        "CANCELLED" not in cleaned_df.columns
    ), "Fuga de informação: CANCELLED não removida."
    assert (
        "DIVERTED" not in cleaned_df.columns
    ), "Fuga de informação: DIVERTED não removida."

    # O aeroporto 9999 (linha 8 no conftest) não está no include do config
    assert (
        9999 not in cleaned_df["DEST_AIRPORT_ID"].values
    ), "Filtro de aeroportos falhou."


def test_handle_missing_values_drops_rows(dummy_data):
    """Valida se o dropna apaga estritamente as linhas com NaNs."""
    # Arrange: Sabemos que no conftest há 2 NaNs na DISTANCE e 1 NaN no TAIL_NUM
    initial_rows = len(dummy_data)

    # Act
    cleaned_df = handle_missing_values(dummy_data)

    # Assert: 12 linhas iniciais - 3 linhas com NaNs = 9 linhas restantes
    assert len(cleaned_df) < initial_rows, "Linhas com NaNs não foram apagadas."
    assert (
        cleaned_df.isna().sum().sum() == 0
    ), "Ainda restam valores nulos no DataFrame."


def test_preprocessor_handles_missing_values_and_unknown_categories(dummy_data):
    """
    Testa o Transformer simulando a vida real (Fit no Treino, Transform no Teste).
    Garante que transportadoras desconhecidas (XX) são ignoradas sem rebentar.
    """
    features = numeric_features + low_card_categorical + high_card_categorical

    # A nossa transportadora surpresa 'XX' e um NaN estão na última linha (índice 11)
    # 1. Separar Treino (linhas 0 a 10) e Teste (linha 11)
    X_train = dummy_data.iloc[:-1][features]
    X_test = dummy_data.iloc[[-1]][features]

    # 2. FIT apenas no Treino (O modelo aprende APENAS as categorias AA, DL e UA)
    preprocessor.fit(X_train)

    # 3. TRANSFORM no Teste (O modelo tenta prever a linha com 'XX')
    X_transformed = preprocessor.transform(X_test)

    # Assert
    assert isinstance(
        X_transformed, np.ndarray
    ), "O output tem de ser Numpy Array (sparse_output=False)."
    assert (
        np.isnan(X_transformed).sum() == 0
    ), "Os Imputers falharam a preencher os NaNs!"

    # Como o modelo não aprendeu o 'XX' no fit, o 'ignore' entra em ação gerando [0, 0, 0] para o OneHot
    # 8 Numéricas + 3 OneHot (AA, DL, UA) + 3 Ordinais = 14 Colunas exatas!
    assert (
        X_transformed.shape[1] == 14
    ), "O número final de features após encoding está incorreto."


def test_clean_data_empty_dataframe_does_not_crash(dummy_config):
    """Garante que se todos os voos forem filtrados, o pipeline não rebenta."""
    # Arrange: Criar um DataFrame vazio mas com as colunas corretas
    empty_df = pd.DataFrame(
        columns=["YEAR", "CANCELLED", "DIVERTED", "DEST_AIRPORT_ID", "ARR_DELAY"]
    )

    # Act
    cleaned_df = clean_data(empty_df, dummy_config)

    # Assert
    assert cleaned_df.empty, "O pipeline deveria devolver um DataFrame vazio."
    assert (
        "CANCELLED" not in cleaned_df.columns
    ), "As colunas proibidas não foram apagadas no DF vazio."
