import csv

import pytest
import pandas as pd
from pathlib import Path
from unittest.mock import patch

from src.data.preprocessing_pipeline import preprocess_data, print_parquet_summary
from src.inference.contract import LEAKAGE_FEATURES

PROJECT_CONFIG = (
    Path(__file__).resolve().parents[2]
    / "configs"
    / "datasets"
    / "bts_flights_config.yaml"
)


def test_preprocess_data_end_to_end(dummy_data, dummy_config, tmp_path):
    """
    Testa o fluxo completo do pipeline de dados:
    Raw Data -> Validate -> Clean -> Feature Eng -> Save Parquet
    """
    # Arrange
    # 1. Definir caminhos temporários seguros para não afetar o projeto real
    fake_data_path = tmp_path / "raw_data"
    fake_config_path = tmp_path / "config.yaml"
    output_parquet_path = tmp_path / "processed" / "test_bts.parquet"

    # 2. Usar 'patch' para interceptar as funções de leitura (merge_csv e load_config)
    # Como não queremos ler ficheiros reais do disco neste teste,
    # forçamos estas funções a devolver os nossos 'dummy_data' e 'dummy_config'
    with patch(
        "src.data.preprocessing_pipeline.merge_csv_bts_flight", return_value=dummy_data
    ), patch("src.data.preprocessing_pipeline.load_config", return_value=dummy_config):

        # Act
        # Correr o orquestrador principal
        processed_df = preprocess_data(
            data_path=fake_data_path,
            config_path=fake_config_path,
            output_path=output_parquet_path,
        )

    # Assert
    # 1. O DataFrame final foi retornado?
    assert isinstance(processed_df, pd.DataFrame), "A função não devolveu um DataFrame."

    # 2. As transformações críticas aconteceram?
    assert (
        "DELAY_CLASS" in processed_df.columns
    ), "O Feature Engineering falhou no pipeline principal."
    assert (
        "ARR_DELAY" not in processed_df.columns
    ), "Leakage detetado: ARR_DELAY não foi apagada."
    assert (
        "CANCELLED" not in processed_df.columns
    ), "Clean Data falhou no pipeline principal."

    # 3. O ficheiro Parquet foi fisicamente criado no disco?
    assert output_parquet_path.exists(), "O ficheiro Parquet não foi guardado."
    assert output_parquet_path.is_file(), "O caminho guardado não é um ficheiro válido."

    # 4. O ficheiro Parquet está íntegro e tem os mesmos dados que o DataFrame retornado?
    saved_parquet = pd.read_parquet(output_parquet_path)
    assert len(saved_parquet) == len(
        processed_df
    ), "O Parquet guardado perdeu linhas face ao DataFrame."
    assert (
        "DELAY_CLASS" in saved_parquet.columns
    ), "A coluna alvo não foi gravada no Parquet."


def test_preprocess_data_invalid_extension_raises_error(
    dummy_data, dummy_config, tmp_path
):
    """Garante que o pipeline recusa guardar num formato que não seja .parquet."""

    fake_data_path = tmp_path / "raw_data"
    fake_config_path = tmp_path / "config.yaml"
    invalid_output_path = (
        tmp_path / "processed" / "test_bts.csv"
    )  # Extensão errada de propósito

    with patch(
        "src.data.preprocessing_pipeline.merge_csv_bts_flight", return_value=dummy_data
    ), patch("src.data.preprocessing_pipeline.load_config", return_value=dummy_config):

        with pytest.raises(ValueError, match="Expected a Parquet output path"):
            preprocess_data(
                data_path=fake_data_path,
                config_path=fake_config_path,
                output_path=invalid_output_path,
            )


def test_print_parquet_summary_raises_error_for_missing_file():
    """Valida que a função utilitária reporta erro se o parquet não existir."""
    with pytest.raises(FileNotFoundError, match="Parquet file does not exist"):
        print_parquet_summary(Path("caminho/inventado/nao_existe.parquet"))


def test_other_flight_features_added_and_arr_delay_never_saved(tmp_path):
    """#55/#54: ARR_DELAY feeds the features from other flights but never reaches the Parquet."""
    raw = pd.DataFrame(
        {
            "FL_DATE": ["2023-03-10"] * 3,
            "TAIL_NUM": ["N1", "N1", "N2"],
            "ORIGIN_AIRPORT_ID": [1, 2, 1],
            "DEST_AIRPORT_ID": [2, 3, 2],
            "CRS_DEP_TIME": [800, 1100, 900],
            "CRS_ARR_TIME": [930, 1230, 1030],
            "CRS_ELAPSED_TIME": [90.0, 90.0, 90.0],
            "ARR_DELAY": [20.0, -5.0, 70.0],
            "ARR_DELAY_NEW": [20.0, 0.0, 70.0],
            "CANCELLED": [0, 0, 0],
            "DIVERTED": [0, 0, 0],
        }
    )
    config = {
        "schema": {
            "required_columns": ["ARR_DELAY_NEW"],
            "columns": {"remove": [], "remove_after_features": ["ARR_DELAY"]},
        },
        "filters": {"include": {"CANCELLED": [0], "DIVERTED": [0]}},
        "prediction": {"lead_minutes": 0},
        "previous_leg": {"max_gap_hours": 24},
        "origin_delays": {"window_hours": 2},
        "target": {
            "input_column": "ARR_DELAY_NEW",
            "output_column": "DELAY_CLASS",
            "classes": {"0": {"min": None, "max": 14}, "1": {"min": 15, "max": None}},
        },
    }
    output = tmp_path / "bts.parquet"
    with patch(
        "src.data.preprocessing_pipeline.merge_csv_bts_flight", return_value=raw
    ), patch("src.data.preprocessing_pipeline.load_config", return_value=config):
        processed = preprocess_data(tmp_path, tmp_path / "c.yaml", output)

    saved = pd.read_parquet(output)
    assert "ARR_DELAY" not in saved.columns
    assert saved.loc[1, "PREV_ARR_DELAY"] == 20
    assert saved.loc[1, "PREV_LEG_STATUS"] == 1
    # Flight 1 departs airport 2 at 11:00; N1 lands there at 09:50, N2 only at 11:40.
    assert saved.loc[1, "ORIGIN_ARR_COUNT"] == 1
    assert saved.loc[1, "ORIGIN_ARR_DELAY_MEAN"] == 20
    assert len(saved) == len(processed) == 3


# A subset of the 109 PREZIP columns, in file order, with values as the BTS
# writes them (quoted text, "0.00" flags, empty cells, trailing comma).
# fmt: off
PREZIP_HEADER = [
    "Year", "Quarter", "Month", "DayofMonth", "DayOfWeek", "FlightDate",
    "Reporting_Airline", "Tail_Number", "Flight_Number_Reporting_Airline",
    "OriginAirportID", "Origin", "DestAirportID", "Dest", "CRSDepTime", "DepTime",
    "DepDelay", "TaxiOut", "WheelsOff", "CRSArrTime", "ArrTime", "ArrDelay",
    "ArrDelayMinutes", "Cancelled", "Diverted", "CRSElapsedTime", "Flights",
    "Distance", "CarrierDelay", "LateAircraftDelay", "Div1Airport",
]
# fmt: on


def _prezip_row(date, tail, route, dep, arr, arr_delay, cancelled=0, late=""):
    (origin_id, origin), (dest_id, dest) = route
    year, month, day = (int(part) for part in date.split("-"))
    # fmt: off
    return [
        year, 1, month, day, 4, date, "AA", tail, "100", origin_id, origin,
        dest_id, dest, f"{dep:04d}", f"{dep + 5:04d}", "5.00", "12.00",
        f"{dep + 17:04d}", f"{arr:04d}", "", f"{arr_delay:.2f}",
        f"{max(arr_delay, 0):.2f}", f"{cancelled:.2f}", "0.00", "90.00", "1.00",
        "500.00", "", late, "",
    ]
    # fmt: on


def _write_prezip_month(raw, rows):
    year = rows[0][0]
    (raw / str(year)).mkdir(parents=True, exist_ok=True)
    with (raw / str(year) / f"{year}_01.csv").open("w", newline="") as f:
        writer = csv.writer(f, quoting=csv.QUOTE_NONNUMERIC)
        writer.writerow(PREZIP_HEADER + [""])
        for row in rows:
            writer.writerow(row + [""])


def test_prezip_files_end_to_end_with_project_config(tmp_path):
    """#57/#68: raw PREZIP files -> only 2022-2023, pipeline names, no outcome saved."""
    a, b, c = (10001, "AAA"), (10002, "BBB"), (10003, "CCC")
    raw = tmp_path / "raw"
    _write_prezip_month(
        raw,
        [
            # N1 lands at BBB at 09:50 (20 min late), before the next leg's cutoff.
            _prezip_row("2022-01-10", "N1", (a, b), 800, 930, 20.0, late="5.00"),
            # On time: LateAircraftDelay is empty and must not drop the flight.
            _prezip_row("2022-01-10", "N1", (b, c), 1100, 1230, -5.0),
            _prezip_row("2022-01-10", "N2", (a, c), 900, 1030, 0.0, cancelled=1),
        ],
    )
    _write_prezip_month(raw, [_prezip_row("2023-01-05", "N3", (a, b), 800, 930, 70)])
    _write_prezip_month(raw, [_prezip_row("2024-01-05", "N4", (a, b), 800, 930, 0)])
    output = tmp_path / "bts.parquet"

    preprocess_data(raw, PROJECT_CONFIG, output)

    saved = pd.read_parquet(output)
    assert sorted(saved["FL_DATE"]) == ["2022-01-10", "2022-01-10", "2023-01-05"]
    assert set(saved.columns) & LEAKAGE_FEATURES == {"DELAY_CLASS"}
    assert not {"CarrierDelay", "WheelsOff", "Div1Airport"} & set(saved.columns)
    assert {"OP_UNIQUE_CARRIER", "TAIL_NUM", "ORIGIN", "DEST"} <= set(saved.columns)
    second_leg = saved[saved["CRS_DEP_TIME"] == 1100].iloc[0]
    assert second_leg["PREV_LEG_STATUS"] == 1
    assert second_leg["PREV_ARR_DELAY"] == 20
    assert list(saved.sort_values(["FL_DATE", "CRS_DEP_TIME"])["DELAY_CLASS"]) == [
        1,
        0,
        2,
    ]
