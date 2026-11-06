import pytest
import pandas as pd
from src.data.validate_data import validate_data

def test_validate_data_success_and_removes_columns(dummy_data, dummy_config):
    """Garante que colunas extra são apagadas e o DataFrame é validado com sucesso."""
    # Act
    result = validate_data(dummy_data, dummy_config)
    
    # Assert
    assert result["valid"] is True, "A validação deveria ter passado."
    assert "COLUNA_EXTRA" not in dummy_data.columns, "A coluna extra não foi removida in-place."
    assert "YEAR" in dummy_data.columns, "Colunas requeridas não devem ser apagadas."

def test_validate_data_missing_required_column_raises_error(dummy_data, dummy_config):
    """Garante que se o professor enviar dados sem uma coluna essencial, o código rebenta (Fail Fast)."""
    # Arrange: Sabotar os dados apagando uma coluna obrigatória
    bad_data = dummy_data.drop(columns=["YEAR"])
    
    # Act & Assert: Esperamos um ValueError específico
    with pytest.raises(ValueError, match="Missing required columns"):
        validate_data(bad_data, dummy_config)

def test_validate_data_target_output_already_exists_raises_error(dummy_data, dummy_config):
    """Garante que o pipeline aborta se o dataset já trouxer a resposta (Prevenir Data Leakage)."""
    # Arrange: Injetar a coluna de output que só deveria ser criada na feature engineering
    dummy_data["DELAY_CLASS"] = 1
    
    # Act & Assert
    with pytest.raises(ValueError, match="Target output column already exists"):
        validate_data(dummy_data, dummy_config)