"""Backward-compatible imports for raw-data merging."""

from pathlib import Path
from typing import Iterable, Mapping, Optional, Union

import pandas as pd

if __package__:
    from .load_data import load_csv
else:
    from load_data import load_csv


PathLike = Union[str, Path]


def merge_csv_bts_flight(
    path: PathLike,
    years: Optional[Iterable[Union[int, str]]] = None,
    columns: Optional[Mapping[str, str]] = None,
) -> pd.DataFrame:
    """Merge the BTS CSV files found in year subdirectories.

    years:   only read these year folders (default: every folder).
    columns: raw name -> pipeline name (`source.columns` in the dataset config).
             Only these columns are loaded, under the pipeline name; a file that
             already uses the pipeline names is read as it is. Default: all
             columns, unchanged.
    """
    raw_path = Path(path)

    if not raw_path.exists():
        raise FileNotFoundError(f"BTS raw-data directory does not exist: {raw_path}")
    if not raw_path.is_dir():
        raise NotADirectoryError(f"BTS raw-data path is not a directory: {raw_path}")

    wanted_years = None if years is None else {str(year) for year in years}
    csv_files = sorted(
        csv_file
        for year_directory in raw_path.iterdir()
        if year_directory.is_dir()
        and (wanted_years is None or year_directory.name in wanted_years)
        for csv_file in year_directory.iterdir()
        if csv_file.is_file() and csv_file.suffix.lower() == ".csv"
    )

    if not csv_files:
        scope = "" if wanted_years is None else f" for years {sorted(wanted_years)}"
        raise FileNotFoundError(
            f"No CSV files found in year subdirectories of: {raw_path}{scope}"
        )

    if columns is None:
        return pd.concat(
            [load_csv(csv_file) for csv_file in csv_files], ignore_index=True
        )

    accepted = set(columns) | set(columns.values())
    return pd.concat(
        [
            load_csv(csv_file, usecols=accepted.__contains__).rename(columns=columns)
            for csv_file in csv_files
        ],
        ignore_index=True,
    )


__all__ = ["merge_csv_bts_flight"]
