import os
from pathlib import Path
from unittest.mock import MagicMock, patch
import pytest

import ingest_era5


def test_dry_run_outputs_all_years_without_client(capsys, monkeypatch, tmp_path):
    monkeypatch.setattr(ingest_era5, "OUT_DIR", tmp_path / "datasets")

    with patch("ingest_era5.cdsapi.Client") as mock_client:
        ingest_era5.ingest_era5_yearly(
            start_year=2017,
            end_year=2026,
            months=["01"],
            days=["01"],
            hours=["00:00"],
            dry_run=True,
        )

    mock_client.assert_not_called()
    out = capsys.readouterr().out
    for year in range(2017, 2027):
        assert f"=== Year chunk: {year} ===" in out
        assert f"era5_single_{year}.grib" in out
        assert f"era5_pressure_{year}_01.grib" in out


def test_payload_and_atomic_write(monkeypatch, tmp_path):
    out_dir = tmp_path / "datasets"
    monkeypatch.setattr(ingest_era5, "OUT_DIR", out_dir)

    calls = []

    def fake_retrieve(dataset, request):
        calls.append((dataset, request))
        fake_result = MagicMock()

        def fake_download(dest):
            dest_path = Path(dest)
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            dest_path.write_bytes(b"GRIB_DATA")

        fake_result.download.side_effect = fake_download
        return fake_result

    fake_client = MagicMock()
    fake_client.retrieve.side_effect = fake_retrieve

    with patch("ingest_era5.cdsapi.Client", return_value=fake_client):
        ingest_era5.ingest_era5_yearly(
            start_year=2017,
            end_year=2018,
            months=["01", "02"],
            days=["01"],
            hours=["00:00", "06:00"],
            area=[25.0, 65.0, 5.0, 85.0],
        )

    # 2 years * (1 single + 2 monthly pressure) = 6 calls
    assert len(calls) == 6

    single_ds, single_req = calls[0]
    assert single_ds == "reanalysis-era5-single-levels"
    assert single_req["year"] == ["2017"]
    assert single_req["data_format"] == "grib"
    assert single_req["download_format"] == "unarchived"
    assert single_req["area"] == [25.0, 65.0, 5.0, 85.0]
    assert "pressure_level" not in single_req

    press_ds, press_req = calls[1]
    assert press_ds == "reanalysis-era5-pressure-levels"
    assert press_req["year"] == ["2017"]
    assert press_req["month"] == ["01"]
    assert press_req["pressure_level"] == ingest_era5.PRESSURE_LEVELS_13

    assert (out_dir / "single_levels" / "era5_single_2017.grib").exists()
    assert (out_dir / "pressure_levels" / "2017" / "era5_pressure_2017_01.grib").exists()
    assert not list(out_dir.rglob("*.part"))


def test_skips_existing_nonempty_files(monkeypatch, tmp_path):
    out_dir = tmp_path / "datasets"
    monkeypatch.setattr(ingest_era5, "OUT_DIR", out_dir)

    existing = out_dir / "single_levels" / "era5_single_2017.grib"
    existing.parent.mkdir(parents=True, exist_ok=True)
    existing.write_bytes(b"EXISTING")

    fake_result = MagicMock()
    fake_result.download.side_effect = lambda dest: Path(dest).write_bytes(b"GRIB")
    fake_client = MagicMock()
    fake_client.retrieve.return_value = fake_result
    with patch("ingest_era5.cdsapi.Client", return_value=fake_client):
        ingest_era5.ingest_era5_yearly(
            start_year=2017,
            end_year=2017,
            months=["01"],
            days=["01"],
            hours=["00:00"],
        )

    # Only pressure_2017_01 should be fetched; single_2017 is skipped
    assert fake_client.retrieve.call_count == 1
    assert existing.read_bytes() == b"EXISTING"
    assert (out_dir / "pressure_levels" / "2017" / "era5_pressure_2017_01.grib").exists()


def test_yearly_pressure_mode(monkeypatch, tmp_path):
    out_dir = tmp_path / "datasets"
    monkeypatch.setattr(ingest_era5, "OUT_DIR", out_dir)

    fake_result = MagicMock()
    fake_result.download.side_effect = lambda dest: Path(dest).write_bytes(b"GRIB")
    fake_client = MagicMock()
    fake_client.retrieve.return_value = fake_result

    with patch("ingest_era5.cdsapi.Client", return_value=fake_client):
        ingest_era5.ingest_era5_yearly(
            start_year=2020,
            end_year=2020,
            months=["01", "02"],
            days=["01"],
            hours=["00:00"],
            split_pressure_by_month=False,
        )

    assert fake_client.retrieve.call_count == 2
    assert (out_dir / "pressure_levels" / "era5_pressure_2020.grib").exists()


@pytest.mark.live
def test_live_smoke_tiny_bbox(monkeypatch, tmp_path):
    """Run with: pytest -m live"""
    if not (Path.home() / ".cdsapirc").exists() and not os.environ.get("CDSAPI_URL"):
        pytest.skip("No CDS credentials configured (~/.cdsapirc).")

    out_dir = tmp_path / "datasets"
    monkeypatch.setattr(ingest_era5, "OUT_DIR", out_dir)

    ingest_era5.ingest_era5_yearly(
        start_year=2024,
        end_year=2024,
        months=["01"],
        days=["01"],
        hours=["00:00", "06:00"],
        area=[25.0, 65.0, 5.0, 85.0],
    )

    single_file = out_dir / "single_levels" / "era5_single_2024.grib"
    press_file = out_dir / "pressure_levels" / "2024" / "era5_pressure_2024_01.grib"
    assert single_file.exists() and single_file.stat().st_size > 0
    assert press_file.exists() and press_file.stat().st_size > 0
