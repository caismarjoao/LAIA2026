import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, FunctionTransformer
import os
import joblib

def converter_para_texto(df):
    return df.where(df.isna(), df.astype(str))

numeric_features = [
    'YEAR', 'QUARTER', 'MONTH', 'DAY_OF_MONTH', 'DAY_OF_WEEK', 
    'OP_CARRIER_FL_NUM', 'CRS_DEP_TIME', 'CRS_ARR_TIME', 
    'CRS_ELAPSED_TIME', 'DISTANCE'
]

# Poucas categorias OneHotEncoder
low_card_categorical = ['OP_UNIQUE_CARRIER']

# Muitas categorias OrdinalEncoder
high_card_categorical = ['TAIL_NUM', 'ORIGIN_AIRPORT_ID', 'DEST_AIRPORT_ID']

# Preenche nulos com a mediana
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median'))
])

# OneHotEncoder
onehot_transformer = Pipeline(steps=[
    ('to_string', FunctionTransformer(converter_para_texto)),
    ('imputer', SimpleImputer(strategy='constant', fill_value='UNKNOWN')),
    ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False)) 
])

# OrdinalEncoder
ordinal_transformer = Pipeline(steps=[
    ('to_string', FunctionTransformer(converter_para_texto)),
    ('imputer', SimpleImputer(strategy='constant', fill_value='UNKNOWN')),
    ('ordinal', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))
])

# 4. Juntar os 3 blocos no ColumnTransformer
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat_onehot', onehot_transformer, low_card_categorical),
        ('cat_ordinal', ordinal_transformer, high_card_categorical)
    ])


# TESTE 

print("A treinar o pipeline com dados simulados de 2022/2023...")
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

print("\nA simular a chegada de dados do professor (anos futuros)...")
test_data = pd.DataFrame({
    'YEAR': [2025],
    'QUARTER': [2],
    'MONTH': [5],
    'DAY_OF_MONTH': [15],
    'DAY_OF_WEEK': [4],
    'OP_CARRIER_FL_NUM': [9999],
    'CRS_DEP_TIME': [1400],
    'CRS_ARR_TIME': [1630],
    'CRS_ELAPSED_TIME': [150.0],
    'DISTANCE': [None],             # Nulo numérico -> Mediana (1000.0)
    'OP_UNIQUE_CARRIER': ['WN'],
    'TAIL_NUM': [None],             # Nulo categórico -> 'UNKNOWN' -> -1.0
    'ORIGIN_AIRPORT_ID': ['XYZ'],   # Categoria nova -> -1.0
    'DEST_AIRPORT_ID': [14027]
})

try:
    processed_test = preprocessor.transform(test_data)
    print("✅ SUCESSO! O código não quebrou.")
    print("Dimensão do output processado:", processed_test.shape)
    print("Output processado:\n", processed_test)
except Exception as e:
    print("❌ ERRO:", e)
    
    
os.makedirs("models", exist_ok=True)
joblib.dump(preprocessor, "models/preprocessing.pkl")
print("Pipeline guardado em models/preprocessing.pkl")