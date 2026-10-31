import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, FunctionTransformer
import os
import joblib

def filter_flights(data, config):
    filters = config.get("filters", {}).get("include", {})

    for column, accepted_values in filters.items():
        data = data[data[column].isin(accepted_values)]

    return data.drop(columns=["CANCELLED", "DIVERTED"], errors="ignore")

def handle_missing_values(data):
    return data.dropna()

def clean_data(data, config):
    data = filter_flights(data, config)
    data = handle_missing_values(data)
    return data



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

# ==========================================
# TREINO REAL 
# ==========================================
# ex: df = pd.read_csv("DATA/T_ONTIME_REPORTING_COMBINED.csv")
# ex: X_train = df[numeric_features + low_card_categorical + high_card_categorical]
# ex: preprocessor.fit(X_train)

# os.makedirs("models", exist_ok=True)
# joblib.dump(preprocessor, "models/preprocessing.pkl")
# print("\nPipeline guardado com sucesso em 'models/preprocessing.pkl'")