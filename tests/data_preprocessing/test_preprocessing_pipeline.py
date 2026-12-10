import pytest
import pandas as pd
from pathlib import Path
from unittest.mock import patch

from src.data.preprocessing_pipeline import preprocess_data, print_parquet_summary


def test_preprocess_data_end_to_end(dummy_data, dummy_config, tmp_path):
    """
    Testa o fluxo completo do pipeline de dados:
    Raw Data -> Validate -> Clean -> Feature Eng -> Save Parquet
    """
    # Arrange
    # 1. Definir caminhos temporários seguros para não afetar o projeto real
    fake_data_path = tmp_path / "raw_data"
    fake_config_path = tmp_path / "config.yaml"
    output_parquet_path = tmp_path / "processed" / "test_bts.parquet"

    # 2. Usar 'patch' para interceptar as funções de leitura (merge_csv e load_config)
    # Como não queremos ler ficheiros reais do disco neste teste,
    # forçamos estas funções a devolver os nossos 'dummy_data' e 'dummy_config'
    with patch(
        "src.data.preprocessing_pipeline.merge_csv_bts_flight", return_value=dummy_data
    ), patch("src.data.preprocessing_pipeline.load_config", return_value=dummy_config):

        # Act
        # Correr o orquestrador principal
        processed_df = preprocess_data(
            data_path=fake_data_path,
            config_path=fake_config_path,
            output_path=output_parquet_path,
        )

    # Assert
    # 1. O DataFrame final foi retornado?
    assert isinstance(processed_df, pd.DataFrame), "A função não devolveu um DataFrame."

    # 2. As transformações críticas aconteceram?
    assert (
        "DELAY_CLASS" in processed_df.columns
    ), "O Feature Engineering falhou no pipeline principal."
    assert (
        "ARR_DELAY" not in processed_df.columns
    ), "Leakage detetado: ARR_DELAY não foi apagada."
    assert (
        "CANCELLED" not in processed_df.columns
    ), "Clean Data falhou no pipeline principal."

    # 3. O ficheiro Parquet foi fisicamente criado no disco?
    assert output_parquet_path.exists(), "O ficheiro Parquet não foi guardado."
    assert output_parquet_path.is_file(), "O caminho guardado não é um ficheiro válido."

    # 4. O ficheiro Parquet está íntegro e tem os mesmos dados que o DataFrame retornado?
    saved_parquet = pd.read_parquet(output_parquet_path)
    assert len(saved_parquet) == len(
        processed_df
    ), "O Parquet guardado perdeu linhas face ao DataFrame."
    assert (
        "DELAY_CLASS" in saved_parquet.columns
    ), "A coluna alvo não foi gravada no Parquet."


def test_preprocess_data_invalid_extension_raises_error(
    dummy_data, dummy_config, tmp_path
):
    """Garante que o pipeline recusa guardar num formato que não seja .parquet."""

    fake_data_path = tmp_path / "raw_data"
    fake_config_path = tmp_path / "config.yaml"
    invalid_output_path = (
        tmp_path / "processed" / "test_bts.csv"
    )  # Extensão errada de propósito

    with patch(
        "src.data.preprocessing_pipeline.merge_csv_bts_flight", return_value=dummy_data
    ), patch("src.data.preprocessing_pipeline.load_config", return_value=dummy_config):

        with pytest.raises(ValueError, match="Expected a Parquet output path"):
            preprocess_data(
                data_path=fake_data_path,
                config_path=fake_config_path,
                output_path=invalid_output_path,
            )


def test_print_parquet_summary_raises_error_for_missing_file():
    """Valida que a função utilitária reporta erro se o parquet não existir."""
    with pytest.raises(FileNotFoundError, match="Parquet file does not exist"):
        print_parquet_summary(Path("caminho/inventado/nao_existe.parquet"))


def test_other_flight_features_added_and_arr_delay_never_saved(tmp_path):
    """#55/#54: ARR_DELAY feeds the features from other flights but never reaches the Parquet."""
    raw = pd.DataFrame(
        {
            "FL_DATE": ["2023-03-10"] * 3,
            "TAIL_NUM": ["N1", "N1", "N2"],
            "ORIGIN_AIRPORT_ID": [1, 2, 1],
            "DEST_AIRPORT_ID": [2, 3, 2],
            "CRS_DEP_TIME": [800, 1100, 900],
            "CRS_ARR_TIME": [930, 1230, 1030],
            "CRS_ELAPSED_TIME": [90.0, 90.0, 90.0],
            "ARR_DELAY": [20.0, -5.0, 70.0],
            "ARR_DELAY_NEW": [20.0, 0.0, 70.0],
            "CANCELLED": [0, 0, 0],
            "DIVERTED": [0, 0, 0],
        }
    )
    config = {
        "schema": {
            "required_columns": ["ARR_DELAY_NEW"],
            "columns": {"remove": [], "remove_after_features": ["ARR_DELAY"]},
        },
        "filters": {"include": {"CANCELLED": [0], "DIVERTED": [0]}},
        "prediction": {"lead_minutes": 0},
        "previous_leg": {"max_gap_hours": 24},
        "origin_delays": {"window_hours": 2},
        "target": {
            "input_column": "ARR_DELAY_NEW",
            "output_column": "DELAY_CLASS",
            "classes": {"0": {"min": None, "max": 14}, "1": {"min": 15, "max": None}},
        },
    }
    output = tmp_path / "bts.parquet"
    with patch(
        "src.data.preprocessing_pipeline.merge_csv_bts_flight", return_value=raw
    ), patch("src.data.preprocessing_pipeline.load_config", return_value=config):
        processed = preprocess_data(tmp_path, tmp_path / "c.yaml", output)

    saved = pd.read_parquet(output)
    assert "ARR_DELAY" not in saved.columns
    assert saved.loc[1, "PREV_ARR_DELAY"] == 20
    assert saved.loc[1, "PREV_LEG_STATUS"] == 1
    # Flight 1 departs airport 2 at 11:00; N1 lands there at 09:50, N2 only at 11:40.
    assert saved.loc[1, "ORIGIN_ARR_COUNT"] == 1
    assert saved.loc[1, "ORIGIN_ARR_DELAY_MEAN"] == 20
    assert len(saved) == len(processed) == 3
