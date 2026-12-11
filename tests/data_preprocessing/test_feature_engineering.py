import pytest

from src.data.feature_engineering import create_delay_class


def test_create_delay_class_boundary_logic(dummy_data, dummy_config):
    """Testa se os limites das classes de atraso (0, 1, 2) são aplicados com exatidão matemática."""
    # Act
    df = create_delay_class(dummy_data.copy(), dummy_config)

    # Assert
    assert "DELAY_CLASS" in df.columns, "Coluna target não foi gerada."
    assert (
        "ARR_DELAY" not in df.columns
    ), "A coluna input não foi apagada (Risco de Data Leakage)."

    # Validação rigorosa linha a linha com base nos dados do conftest
    # ARR_DELAY injetados: [-10, 15, 16, 45, 46, 120, 10, 10, 10, 10, 10, -5]
    expected_classes = [0, 0, 1, 1, 2, 2, 0, 0, 0, 0, 0, 0]

    assert (
        df["DELAY_CLASS"].tolist() == expected_classes
    ), "Falha na classificação dos limites de atraso."


def test_create_delay_class_unmatched_value_raises_error(dummy_data, dummy_config):
    """Se aparecer um valor que não cabe nas regras do YAML, deve abortar (Fail Fast)."""
    # Arrange: Sabotar o YAML limitando a classe 2 ao máximo de 100 minutos
    dummy_config["target"]["classes"]["2"]["max"] = 100

    # O valor 120 (na linha 5 do dummy_data) vai ficar sem classe atribuída
    # Act & Assert
    with pytest.raises(ValueError, match="Delay value has no matching class"):
        create_delay_class(dummy_data, dummy_config)
