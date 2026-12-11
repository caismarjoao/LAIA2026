from pathlib import Path

import pandas as pd
import pytest

from src.data.load_data import load_config, load_csv
from src.data.merge_raw_csv import merge_csv_bts_flight


def test_load_csv_raises_error_for_missing_file():
    """Garante erro claro ao tentar ler CSV que não existe."""
    with pytest.raises(FileNotFoundError, match="CSV file does not exist"):
        load_csv(Path("caminho/falso/dados.csv"))


def test_load_csv_raises_error_for_wrong_extension(tmp_path):
    """Garante que rejeita ficheiros que não sejam .csv"""
    # tmp_path é uma fixture nativa do pytest que cria pastas temporárias
    fake_txt = tmp_path / "dados.txt"
    fake_txt.touch()  # Cria o ficheiro vazio

    with pytest.raises(ValueError, match="Expected a CSV file"):
        load_csv(fake_txt)


def test_load_config_raises_error_for_missing_file():
    """Garante erro claro ao tentar ler YAML que não existe."""
    with pytest.raises(FileNotFoundError, match="Configuration file does not exist"):
        load_config(Path("configs/falso.yaml"))


def test_merge_csv_bts_flight_success(tmp_path):
    """
    Testa se o orquestrador consegue ler múltiplos ficheiros CSV
    dentro de sub-pastas separadas por anos e fundi-los corretamente.
    """
    # Arrange: Criar pastas e ficheiros falsos fisicamente no disco temporário
    # Pasta do ano 2022 com 1 ficheiro
    year_dir_1 = tmp_path / "2022"
    year_dir_1.mkdir()
    (year_dir_1 / "jan_2022.csv").write_text("YEAR,FLIGHT\n2022,A1\n")

    # Pasta do ano 2023 com 1 ficheiro
    year_dir_2 = tmp_path / "2023"
    year_dir_2.mkdir()
    (year_dir_2 / "jan_2023.csv").write_text("YEAR,FLIGHT\n2023,B2\n")

    # Act: Mandar o código ler a pasta principal (tmp_path)
    merged_df = merge_csv_bts_flight(tmp_path)

    # Assert
    assert isinstance(merged_df, pd.DataFrame), "Não retornou um DataFrame."
    assert len(merged_df) == 2, "Deveria ter lido 2 linhas no total (uma de cada CSV)."
    assert list(merged_df["YEAR"]) == [
        2022,
        2023,
    ], "Os dados lidos não correspondem aos CSVs criados."


def _write_years(root, rows_by_year, header):
    for year, rows in rows_by_year.items():
        (root / str(year)).mkdir()
        lines = [header] + rows
        (root / str(year) / f"{year}_01.csv").write_text("\n".join(lines) + "\n")


def test_merge_reads_only_configured_years(tmp_path):
    """#68: 2024+ is lookup data and must never be read for training."""
    _write_years(
        tmp_path, {2022: ["2022"], 2023: ["2023"], 2024: ["2024"]}, header="YEAR"
    )

    merged = merge_csv_bts_flight(tmp_path, years=[2022, 2023])

    assert sorted(merged["YEAR"]) == [2022, 2023]


def test_merge_without_files_for_the_years_fails(tmp_path):
    _write_years(tmp_path, {2024: ["2024"]}, header="YEAR")

    with pytest.raises(FileNotFoundError, match="for years"):
        merge_csv_bts_flight(tmp_path, years=[2022])


def test_merge_selects_and_renames_prezip_columns(tmp_path):
    """#57: PREZIP names become pipeline names; other columns are never loaded."""
    # PREZIP lines end with a comma -> an extra unnamed column.
    _write_years(
        tmp_path,
        {2022: ['2022-01-14,"YX",12.00,5.00,']},
        header='"FlightDate","Reporting_Airline","CarrierDelay","TaxiOut",',
    )

    merged = merge_csv_bts_flight(
        tmp_path,
        columns={
            "FlightDate": "FL_DATE",
            "Reporting_Airline": "OP_UNIQUE_CARRIER",
            "TaxiOut": "TAXI_OUT",
        },
    )

    assert list(merged.columns) == ["FL_DATE", "OP_UNIQUE_CARRIER", "TAXI_OUT"]
    assert merged.loc[0, "OP_UNIQUE_CARRIER"] == "YX"
    assert merged.loc[0, "TAXI_OUT"] == 5


def test_merge_accepts_files_already_using_pipeline_names(tmp_path):
    """TranStats form downloads (already FL_DATE, ...) keep working."""
    _write_years(
        tmp_path,
        {2022: ["2022-01-14,AA,9"]},
        header="FL_DATE,OP_UNIQUE_CARRIER,CARRIER_DELAY",
    )

    merged = merge_csv_bts_flight(
        tmp_path,
        columns={"FlightDate": "FL_DATE", "Reporting_Airline": "OP_UNIQUE_CARRIER"},
    )

    assert list(merged.columns) == ["FL_DATE", "OP_UNIQUE_CARRIER"]
