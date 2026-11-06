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
