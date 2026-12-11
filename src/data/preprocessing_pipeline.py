"""Data preprocessing pipeline."""

from pathlib import Path
from typing import Union

import pandas as pd
import pyarrow.parquet as parquet

from src.data.load_data import load_config
from src.data.merge_raw_csv import merge_csv_bts_flight
from src.data.validate_data import validate_data
from src.data.clean_data import clean_data
from src.data.feature_engineering import feature_engineering
from src.data.origin_delay_features import (
    add_origin_delay_features,
    add_origin_departure_features,
)
from src.data.previous_leg_features import add_previous_leg_features

PathLike = Union[str, Path]


def print_parquet_summary(path: PathLike) -> None:
    """Print columns, first ten rows and row count from a Parquet file."""
    parquet_path = Path(path)
    if not parquet_path.exists():
        raise FileNotFoundError(f"Parquet file does not exist: {parquet_path}")
    if not parquet_path.is_file():
        raise IsADirectoryError(f"Parquet path is not a file: {parquet_path}")

    parquet_file = parquet.ParquetFile(parquet_path)
    data = parquet_file.read_row_group(0).slice(0, 10).to_pandas()
    print("Columns:")
    print(parquet_file.schema.names)
    print("\nFirst 10 rows:")
    print(data.head(10))
    print(f"\nNumber of rows: {parquet_file.metadata.num_rows}")


def add_other_flight_features(data: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Features from other flights (#55, #54), with the configured parameters.

    Every section uses the same prediction time (prediction.lead_minutes); the
    anti-leakage tests (#68) call this function, so they check what is trained.
    """
    lead_minutes = config.get("prediction", {}).get("lead_minutes")
    for section, add_features in (
        ("previous_leg", add_previous_leg_features),
        ("origin_delays", add_origin_delay_features),
        ("origin_departures", add_origin_departure_features),
    ):
        if config.get(section) is not None:
            if lead_minutes is None:
                raise ValueError(f"'{section}' needs prediction.lead_minutes")
            data = add_features(data, lead_minutes=lead_minutes, **config[section])
    return data


def preprocess_data(
    data_path: PathLike,
    config_path: PathLike,
    output_path: PathLike,
) -> pd.DataFrame:
    """Load, validate and save the processed BTS flight data as Parquet."""
    # LOAD CONFIG
    config = load_config(config_path)

    # LOAD RAW DATA: only the configured years and columns (#57, #68)
    data = merge_csv_bts_flight(
        data_path,
        years=config.get("dataset", {}).get("years"),
        columns=config.get("source", {}).get("columns"),
    )

    # VALIDATE DATA
    validate_data(data, config)

    # CLEAN DATA
    data = clean_data(data, config)

    # FEATURES FROM OTHER FLIGHTS (#55, #54): only outcomes known before the
    # prediction time, computed after cancelled/diverted legs are removed.
    data = add_other_flight_features(data, config)
    remove_after = (
        config.get("schema", {}).get("columns", {}).get("remove_after_features", [])
    )
    data = data.drop(columns=remove_after, errors="ignore")

    # FEATURE ENGINEERING
    data = feature_engineering(data, config)

    # SAVE AS PARQUET
    parquet_path = Path(output_path)
    if parquet_path.suffix.lower() != ".parquet":
        raise ValueError(f"Expected a Parquet output path, got: {parquet_path}")
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    data.to_parquet(parquet_path, index=False)

    return data


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[2]
    preprocess_data(
        data_path=project_root / "data" / "raw" / "bts",
        config_path=project_root / "configs" / "datasets" / "bts_flights_config.yaml",
        output_path=project_root / "data" / "processed" / "bts.parquet",
    )
    print_parquet_summary(project_root / "data" / "processed" / "bts.parquet")


__all__ = ["preprocess_data", "print_parquet_summary"]
