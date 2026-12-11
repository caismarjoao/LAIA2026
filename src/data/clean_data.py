import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    StandardScaler,
    TargetEncoder,
)

from src.data.calendar_features import DERIVED_CALENDAR_FEATURES


def filter_flights(data, config):
    filters = config.get("filters", {}).get("include", {})

    for column, accepted_values in filters.items():
        data = data[data[column].isin(accepted_values)]

    return data.drop(columns=["CANCELLED", "DIVERTED"], errors="ignore")


def handle_missing_values(data, keep_missing=()):
    """Drop rows with missing values, ignoring the columns in `keep_missing`."""
    subset = [column for column in data.columns if column not in set(keep_missing)]
    return data.dropna(subset=subset)


FILTER_ONLY_COLUMNS = ["CANCELLED", "DIVERTED"]


def clean_data(data, config):
    """filter_flights + handle_missing_values in a single row selection.

    Same result as applying them one after the other, but the full table is
    copied once instead of once per filter (the training VM ran out of memory).
    """
    filters = config.get("filters", {}).get("include", {})
    # Outcomes kept only for the features from other flights (often missing,
    # e.g. LATE_AIRCRAFT_DELAY) must not drop the flight.
    keep_missing = set(
        config.get("schema", {}).get("columns", {}).get("remove_after_features", [])
    )
    columns = [c for c in data.columns if c not in FILTER_ONLY_COLUMNS]

    keep = np.ones(len(data), dtype=bool)
    for column, accepted_values in filters.items():
        keep &= data[column].isin(accepted_values).to_numpy()
    for column in columns:
        if column not in keep_missing:
            keep &= data[column].notna().to_numpy()
    return data.loc[keep, columns]


def converter_para_texto(df):
    return df.where(df.isna(), df.astype(str))


# Features numéricas processadas pelo ColumnTransformer (raw + derivadas de FL_DATE, sem YEAR)
numeric_features = [
    "CRS_DEP_TIME",
    "DISTANCE",
    *DERIVED_CALENDAR_FEATURES,
]

low_card_categorical = ["OP_UNIQUE_CARRIER"]
high_card_categorical = [
    "TAIL_NUM",
    "ORIGIN_AIRPORT_ID",
    "DEST_AIRPORT_ID",
    "OP_CARRIER_FL_NUM",
]

# Lista exata de features de entrada (antes de derivar FL_DATE)
input_features = [
    "FL_DATE",
    "CRS_DEP_TIME",
    "DISTANCE",
    *low_card_categorical,
    *high_card_categorical,
]

numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
)

onehot_transformer = Pipeline(
    steps=[
        ("to_string", FunctionTransformer(converter_para_texto)),
        ("imputer", SimpleImputer(strategy="constant", fill_value="UNKNOWN")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]
)

target_enc_transformer = Pipeline(
    steps=[
        ("to_string", FunctionTransformer(converter_para_texto)),
        ("imputer", SimpleImputer(strategy="constant", fill_value="UNKNOWN")),
        (
            "target_enc",
            TargetEncoder(
                target_type="auto",
                smooth="auto",
                cv=5,
                # Os folds internos são baralhados: sem seed, cada treino dava
                # encodings (e modelos) diferentes com os mesmos dados.
                random_state=42,
            ),
        ),
    ]
)


def make_preprocessor(numeric=(), low_card=(), high_card=()) -> ColumnTransformer:
    """Same transformers for any feature set; defaults to the production features."""
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, [*numeric_features, *numeric]),
            ("cat_onehot", onehot_transformer, [*low_card_categorical, *low_card]),
            (
                "cat_target",
                target_enc_transformer,
                [*high_card_categorical, *high_card],
            ),
        ]
    )


preprocessor = make_preprocessor()
