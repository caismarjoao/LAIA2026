import pandas as pd
import numpy as np
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.models.train import preprocessor

def test_pipeline_resiliencia_dados_anomalos():
    """
    Testa se o pipeline sobrevive a nulos e categorias desconhecidas.
    """
    # 1. Dados de treino simulados (para o pipeline aprender a estrutura)
    train_data = pd.DataFrame({
        'YEAR': [2022, 2022, 2023],
        'QUARTER': [1, 2, 3],
        'MONTH': [1, 5, 8],
        'DAY_OF_MONTH': [10, 15, 20],
        'DAY_OF_WEEK': [1, 4, 7],
        'OP_CARRIER_FL_NUM': [1040, 2076, 3437],
        'CRS_DEP_TIME': [910, 1320, 1740],
        'CRS_ARR_TIME': [1100, 1515, 1925],
        'CRS_ELAPSED_TIME': [120.0, 180.0, 200.0],
        'DISTANCE': [500.0, 1000.0, 1500.0],
        'OP_UNIQUE_CARRIER': ['WN', 'DL', 'AA'],
        'TAIL_NUM': ['N475HA', 'N483HA', 'N484HA'],
        'ORIGIN_AIRPORT_ID': [12889, 14027, 11292],
        'DEST_AIRPORT_ID': [14027, 12889, 11292]
    })

    preprocessor.fit(train_data)

    # 2. Injetar dados anómalos (Extremos)
    test_data_extended = pd.DataFrame({
        'YEAR': [2025, 2025, 2025, 2025],
        'QUARTER': [1, 2, 3, 4],
        'MONTH': [1, 6, 8, 12],
        'DAY_OF_MONTH': [5, 15, 20, 25],
        'DAY_OF_WEEK': [2, 4, 7, 1],
        'OP_CARRIER_FL_NUM': [1234, 5678, 9101, 9999],
        'CRS_DEP_TIME': [800, 1400, 1700, 2200],
        'CRS_ARR_TIME': [1000, 1600, 1900, 2350],
        'CRS_ELAPSED_TIME': [150.0, None, 200.0, None], 
        'DISTANCE': [None, 800.0, None, 500.0],        
        'OP_UNIQUE_CARRIER': ['AA', 'NOVA_AIRLINES', 'WN', None], 
        'TAIL_NUM': ['N484HA', 'MATRICULA_INVENTADA', 'N475HA', None], 
        'ORIGIN_AIRPORT_ID': [11292, 99999, 12889, None], 
        'DEST_AIRPORT_ID': [14027, 12889, 88888, None]    
    })

    # 3. Transformar (Se o código quebrar, o teste falha automaticamente)
    processed_test_ext = preprocessor.transform(test_data_extended)
    
    # 4. Assegurar que o output tem o formato correto (asserts)
    # Se isto não for verdade, o pytest avisa do erro
    assert processed_test_ext.shape == (4, 16), f"Formato incorreto. Esperado (4, 16), obtido {processed_test_ext.shape}"