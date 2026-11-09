from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (
    OneHotEncoder,
    OrdinalEncoder,
    FunctionTransformer,
    StandardScaler,
)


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


# 1. Features definidas após EDA (Removidas as variáveis de Data Leakage)
numeric_features = [
    "YEAR",
    "QUARTER",
    "MONTH",
    "DAY_OF_MONTH",
    "DAY_OF_WEEK",
    "OP_CARRIER_FL_NUM",
    "CRS_DEP_TIME",
    "DISTANCE",
]

low_card_categorical = ["OP_UNIQUE_CARRIER"]
high_card_categorical = ["TAIL_NUM", "ORIGIN_AIRPORT_ID", "DEST_AIRPORT_ID"]

# 2. Pipeline Numérico (Mediana + Normalização)
numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        (
            "scaler",
            StandardScaler(),
        ),  # <--- Esta é a linha que fecha a tua tarefa da Normalização!
    ]
)

# 3. Pipeline OneHotEncoder
onehot_transformer = Pipeline(
    steps=[
        ("to_string", FunctionTransformer(converter_para_texto)),
        ("imputer", SimpleImputer(strategy="constant", fill_value="UNKNOWN")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]
)

# 4. Pipeline OrdinalEncoder
ordinal_transformer = Pipeline(
    steps=[
        ("to_string", FunctionTransformer(converter_para_texto)),
        ("imputer", SimpleImputer(strategy="constant", fill_value="UNKNOWN")),
        (
            "ordinal",
            OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
        ),
    ]
)

# 5. Juntar os 3 blocos no ColumnTransformer final
preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat_onehot", onehot_transformer, low_card_categorical),
        ("cat_ordinal", ordinal_transformer, high_card_categorical),
    ]
)
