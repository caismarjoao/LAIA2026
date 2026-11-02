import pytest
import pandas as pd
import numpy as np

# Importar o que acabaste de criar no clean_data.py
from src.data.clean_data import (
    clean_data, 
    preprocessor, 
    numeric_features, 
    low_card_categorical, 
    high_card_categorical
)

@pytest.fixture
def sample_raw_data():
    """Cria um DataFrame simulado com a estrutura dos voos."""
    return pd.DataFrame({
        'YEAR': [2023, 2023, 2023, 2023],
        'QUARTER': [1, 1, 1, 1],
        'MONTH': [1, 1, 1, 1],
        'DAY_OF_MONTH': [1, 2, 3, 4],
        'DAY_OF_WEEK': [1, 2, 3, 4],
        'OP_CARRIER_FL_NUM': [100, 200, 300, 400],
        'CRS_DEP_TIME': [800, 1500, 2000, 1200],
        'DISTANCE': [500, 1000, 1500, 800],
        'OP_UNIQUE_CARRIER': ['WN', 'DL', 'AA', 'WN'],
        'TAIL_NUM': ['N123', 'N456', np.nan, 'N789'], # Inclui um nulo propositado
        'ORIGIN_AIRPORT_ID': [101, 102, 103, 104],
        'DEST_AIRPORT_ID': [201, 202, 203, 204],
        'CANCELLED': [0, 1, 0, 0],
        'DIVERTED': [0, 0, 0, 0],
        'ARR_DELAY': [10.0, np.nan, -5.0, 0.0]
    })

def test_preprocessor_runs_without_crashing(sample_raw_data):
    """Garante que o ColumnTransformer faz fit_transform sem rebentar com nulos ou strings."""
    # Selecionar apenas as colunas que o preprocessor espera receber
    features = numeric_features + low_card_categorical + high_card_categorical
    X = sample_raw_data[features]
    
    # Executar o pipeline
    X_transformed = preprocessor.fit_transform(X)
    
    # Validações
    assert X_transformed is not None, "O output do transformer não pode ser nulo"
    assert X_transformed.shape[0] == 4, "O número de linhas transformadas deve ser igual ao input"
    
def test_clean_data_removes_forbidden_columns(sample_raw_data):
    """Garante que a função clean_data remove as variáveis de fuga de informação (CANCELLED, etc)."""
    config_dummy = {"filters": {"include": {}}}
    
    cleaned_df = clean_data(sample_raw_data, config_dummy)
    
    assert "CANCELLED" not in cleaned_df.columns, "A coluna CANCELLED deve ser removida"
    assert "DIVERTED" not in cleaned_df.columns, "A coluna DIVERTED deve ser removida"