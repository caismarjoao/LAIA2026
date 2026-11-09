import pytest
import pandas as pd
import numpy as np


@pytest.fixture
def dummy_config():
    """Configuração falsa global para todos os testes."""
    return {
        "schema": {
            "required_columns": [
                "YEAR",
                "ARR_DELAY",
                "CANCELLED",
                "DIVERTED",
                "DEST_AIRPORT_ID",
            ],
            "columns": {"remove": ["COLUNA_EXTRA"]},
        },
        "filters": {
            "include": {
                "DEST_AIRPORT_ID": [
                    1001,
                    1002,
                    1003,
                ]  # O aeroporto 9999 tem de ser barrado
            }
        },
        "target": {
            "input_column": "ARR_DELAY",
            "output_column": "DELAY_CLASS",
            "classes": {
                "0": {"min": None, "max": 15},
                "1": {"min": 16, "max": 45},
                "2": {"min": 46, "max": None},
            },
        },
    }


@pytest.fixture
def dummy_data():
    """
    Dataset falso expandido para cobrir Edge Cases (Casos Extremos):
    - Linha 0 a 5: Limites exatos do Target (-10, 15, 16, 45, 46).
    - Linha 6 e 7: Voos Cancelados e Divergidos.
    - Linha 8: Aeroporto de destino não autorizado pelo filtro.
    - Linha 9 e 10: NaNs numéricos e categóricos para testar o dropna/imputer.
    - Linha 11: Transportadora não vista no treino (XX) para testar o 'ignore' do encoder.
    """
    return pd.DataFrame(
        {
            "YEAR": [
                2022,
                2022,
                2023,
                2023,
                2023,
                2023,
                2022,
                2022,
                2022,
                2023,
                2023,
                2023,
            ],
            "QUARTER": [1, 1, 2, 2, 3, 3, 4, 4, 1, 1, 2, 2],
            "MONTH": [1, 1, 4, 4, 7, 7, 10, 10, 1, 1, 5, 5],
            "DAY_OF_MONTH": [1, 15, 1, 15, 10, 20, 5, 25, 12, 18, 22, 30],
            "DAY_OF_WEEK": [1, 5, 2, 6, 3, 7, 4, 1, 5, 6, 3, 4],
            "OP_CARRIER_FL_NUM": [
                101,
                102,
                201,
                202,
                301,
                302,
                401,
                402,
                501,
                502,
                601,
                602,
            ],
            "CRS_DEP_TIME": [
                800,
                830,
                900,
                930,
                1000,
                1030,
                1100,
                1130,
                1200,
                1230,
                1300,
                1330,
            ],
            "DISTANCE": [
                500,
                600,
                1500,
                200,
                300,
                400,
                800,
                900,
                1000,
                np.nan,
                450,
                np.nan,
            ],  # 2 NaNs
            "OP_UNIQUE_CARRIER": [
                "AA",
                "DL",
                "UA",
                "DL",
                "AA",
                "UA",
                "AA",
                "DL",
                "UA",
                "AA",
                "DL",
                "XX",
            ],  # XX é desconhecido
            "TAIL_NUM": [
                "N123",
                "N456",
                "N789",
                "N321",
                "N654",
                "N987",
                "N111",
                "N222",
                "N333",
                "N444",
                np.nan,
                "N666",
            ],  # 1 NaN
            "ORIGIN_AIRPORT_ID": [
                1000,
                1000,
                1000,
                2000,
                2000,
                2000,
                3000,
                3000,
                3000,
                1000,
                2000,
                3000,
            ],
            "DEST_AIRPORT_ID": [
                1001,
                1002,
                1003,
                1001,
                1002,
                1003,
                1001,
                1002,
                9999,
                1001,
                1002,
                1003,
            ],  # 9999 vai falhar o filtro
            "CANCELLED": [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0],  # 1 Cancelado
            "DIVERTED": [0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0],  # 1 Divergido
            # Testar a fundo os limites das classes (0 a 15, 16 a 45, 46+)
            "ARR_DELAY": [-10, 15, 16, 45, 46, 120, 10, 10, 10, 10, 10, -5],
            "COLUNA_EXTRA": ["lixo"] * 12,  # Testar se colunas inúteis são removidas
        }
    )
