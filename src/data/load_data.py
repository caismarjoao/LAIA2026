"""Utilities for loading data files and configuration."""

from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Union

import pandas as pd
import yaml

PathLike = Union[str, Path]
Config = Mapping[str, Any]


def load_csv(
    path: PathLike, usecols: Optional[Callable[[str], bool]] = None
) -> pd.DataFrame:
    """Load one CSV file into a DataFrame (only the columns accepted by `usecols`)."""
    csv_path = Path(path)

    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file does not exist: {csv_path}")
    if not csv_path.is_file():
        raise IsADirectoryError(f"CSV path is not a file: {csv_path}")
    if csv_path.suffix.lower() != ".csv":
        raise ValueError(f"Expected a CSV file, got: {csv_path}")

    return pd.read_csv(csv_path, usecols=usecols)


def load_config(path: PathLike) -> Config:
    """Load a YAML configuration file."""
    config_path = Path(path)

    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file does not exist: {config_path}")
    if not config_path.is_file():
        raise IsADirectoryError(f"Configuration path is not a file: {config_path}")

    with config_path.open(encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)

    if not isinstance(config, Mapping):
        raise ValueError("Configuration file must contain a YAML mapping.")

    return config


__all__ = ["load_csv", "load_config"]
