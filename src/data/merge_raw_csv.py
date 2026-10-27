"""Backward-compatible imports for raw-data merging."""

from pathlib import Path
from typing import Union

import pandas as pd

if __package__:
    from .load_data import load_csv
else:
    from load_data import load_csv


PathLike = Union[str, Path]


def merge_csv_bts_flight(path: PathLike) -> pd.DataFrame:
    """Merge all BTS CSV files found in year subdirectories."""
    raw_path = Path(path)

    if not raw_path.exists():
        raise FileNotFoundError(f"BTS raw-data directory does not exist: {raw_path}")
    if not raw_path.is_dir():
        raise NotADirectoryError(f"BTS raw-data path is not a directory: {raw_path}")

    csv_files = sorted(
        csv_file
        for year_directory in raw_path.iterdir()
        if year_directory.is_dir()
        for csv_file in year_directory.iterdir()
        if csv_file.is_file() and csv_file.suffix.lower() == ".csv"
    )

    if not csv_files:
        raise FileNotFoundError(
            f"No CSV files found in year subdirectories of: {raw_path}"
        )

    return pd.concat([load_csv(csv_file) for csv_file in csv_files], ignore_index=True)


__all__ = ["merge_csv_bts_flight"]
