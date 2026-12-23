from pathlib import Path
import cdsapi

DATASET_SINGLE = "reanalysis-era5-single-levels"
DATASET_PRESSURE = "reanalysis-era5-pressure-levels"

ROOT_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT_DIR / "datasets"

PRESSURE_LEVELS_13 = [
    "50", "100", "150", "200", "250", "300",
    "400", "500", "600", "700", "850", "925", "1000",
]

PRESSURE_VARS = [
    "geopotential",
    "specific_humidity",
    "temperature",
    "u_component_of_wind",
    "v_component_of_wind",
    "vertical_velocity",
]

SINGLE_VARS = [
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "2m_dewpoint_temperature",
    "2m_temperature",
    "mean_sea_level_pressure",
    "sea_surface_temperature",
    "surface_pressure",
    "total_precipitation",
]

ALL_MONTHS = [f"{m:02d}" for m in range(1, 13)]
ALL_DAYS = [f"{d:02d}" for d in range(1, 32)]
ALL_HOURS = [f"{h:02d}:00" for h in range(24)]


def _download_chunk(
    client: cdsapi.Client | None,
    dataset: str,
    request: dict,
    final_path: Path,
    dry_run: bool = False,
) -> None:
    final_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = final_path.with_suffix(final_path.suffix + ".part")

    if dry_run:
        print(f"[dry-run] {dataset} -> {final_path}")
        return

    if final_path.exists() and final_path.stat().st_size > 0:
        print(f"[skip] {final_path}")
        return

    if client is None:
        raise ValueError("cdsapi.Client is required when dry_run=False.")

    print(f"[fetch] {final_path.name}")
    client.retrieve(dataset, request).download(str(part_path))
    part_path.replace(final_path)
    print(f"[saved] {final_path}")


def ingest_era5_yearly(
    start_year: int = 2017,
    end_year: int = 2026,
    months: list[str] = ALL_MONTHS,
    days: list[str] = ALL_DAYS,
    hours: list[str] = ALL_HOURS,
    pressure_levels: list[str] = PRESSURE_LEVELS_13,
    area: list[float] | None = None,  # [North, West, South, East]
    split_pressure_by_month: bool = True,
    split_single_by_month: bool = False,
    dry_run: bool = False,
) -> None:
    """
    Download hourly ERA5 single-level and pressure-level data.

    `split_pressure_by_month=True` writes monthly files under `datasets/pressure_levels/<year>/`.
    `split_single_by_month=True` writes monthly files under `datasets/single_levels/<year>/`,
    automatically skipping if a full-year `era5_single_<year>.grib` already exists.
    """
    client = None if dry_run else cdsapi.Client()

    for year in range(start_year, end_year + 1):
        year_str = str(year)
        print(f"=== Year chunk: {year} ===")

        yearly_single = OUT_DIR / "single_levels" / f"era5_single_{year}.grib"
        if split_single_by_month:
            if yearly_single.exists() and yearly_single.stat().st_size > 0:
                print(f"[skip] {yearly_single} already exists (covers all months of {year})")
            else:
                for month in months:
                    single_request: dict = {
                        "product_type": ["reanalysis"],
                        "variable": SINGLE_VARS,
                        "year": [year_str],
                        "month": [month],
                        "day": days,
                        "time": hours,
                        "data_format": "grib",
                        "download_format": "unarchived",
                    }
                    if area is not None:
                        single_request["area"] = area

                    _download_chunk(
                        client,
                        DATASET_SINGLE,
                        single_request,
                        OUT_DIR / "single_levels" / year_str / f"era5_single_{year}_{month}.grib",
                        dry_run=dry_run,
                    )
        else:
            single_request = {
                "product_type": ["reanalysis"],
                "variable": SINGLE_VARS,
                "year": [year_str],
                "month": months,
                "day": days,
                "time": hours,
                "data_format": "grib",
                "download_format": "unarchived",
            }
            if area is not None:
                single_request["area"] = area

            _download_chunk(
                client,
                DATASET_SINGLE,
                single_request,
                yearly_single,
                dry_run=dry_run,
            )

        if split_pressure_by_month:
            for month in months:
                pressure_request: dict = {
                    "product_type": ["reanalysis"],
                    "variable": PRESSURE_VARS,
                    "year": [year_str],
                    "month": [month],
                    "day": days,
                    "time": hours,
                    "pressure_level": pressure_levels,
                    "data_format": "grib",
                    "download_format": "unarchived",
                }
                if area is not None:
                    pressure_request["area"] = area

                _download_chunk(
                    client,
                    DATASET_PRESSURE,
                    pressure_request,
                    OUT_DIR
                    / "pressure_levels"
                    / year_str
                    / f"era5_pressure_{year}_{month}.grib",
                    dry_run=dry_run,
                )
        else:
            pressure_request = {
                "product_type": ["reanalysis"],
                "variable": PRESSURE_VARS,
                "year": [year_str],
                "month": months,
                "day": days,
                "time": hours,
                "pressure_level": pressure_levels,
                "data_format": "grib",
                "download_format": "unarchived",
            }
            if area is not None:
                pressure_request["area"] = area

            _download_chunk(
                client,
                DATASET_PRESSURE,
                pressure_request,
                OUT_DIR / "pressure_levels" / f"era5_pressure_{year}.grib",
                dry_run=dry_run,
            )


if __name__ == "__main__":
    ingest_era5_yearly(2017, 2026)
