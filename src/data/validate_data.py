"""Validation utilities for raw datasets."""

from pathlib import Path
from typing import Any, Mapping, Union

import pandas as pd

if __package__:
    from .load_data import load_config
else:
    from load_data import load_config


PathLike = Union[str, Path]
Config = Union[PathLike, Mapping[str, Any]]


def validate_data(data: pd.DataFrame, config: Config) -> dict[str, Any]:
    """Validate a DataFrame according to a dataset configuration.

    The configuration must contain ``schema.required_columns`` and may contain
    ``schema.columns.remove`` and ``target.input_column``/``target.output_column``.

    Columns listed in ``schema.columns.remove`` are removed in place. The
    ``schema.columns.forbidden`` setting is ignored.
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas.DataFrame")

    dataset_config = config if isinstance(config, Mapping) else load_config(config)
    schema = dataset_config.get("schema", {})
    if not isinstance(schema, Mapping):
        raise ValueError("Configuration field 'schema' must be a mapping.")

    required_columns = schema.get("required_columns", [])
    columns_config = schema.get("columns", {})
    if not isinstance(required_columns, list):
        raise ValueError(
            "Configuration field 'schema.required_columns' must be a list."
        )
    if not isinstance(columns_config, Mapping):
        raise ValueError("Configuration field 'schema.columns' must be a mapping.")

    remove_columns = columns_config.get("remove", [])
    if not isinstance(remove_columns, list):
        raise ValueError("Configuration field 'schema.columns.remove' must be a list.")

    missing_columns = [
        column for column in required_columns if column not in data.columns
    ]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    remove_found = [column for column in remove_columns if column in data.columns]
    target_config = dataset_config.get("target", {})
    if not isinstance(target_config, Mapping):
        raise ValueError("Configuration field 'target' must be a mapping.")

    target_input = target_config.get("input_column")
    target_output = target_config.get("output_column")
    if target_input and target_input not in data.columns:
        raise ValueError(f"Target input column not found: {target_input}")
    if target_output and target_output in data.columns:
        raise ValueError(f"Target output column already exists: {target_output}")

    data.drop(columns=remove_found, inplace=True)

    return {
        "valid": True,
        "rows": len(data),
        "columns": list(data.columns),
        "removed_columns": remove_found,
    }
