# ERA5 Ingestion Workspace

This repository contains the ERA5 reanalysis ingestion script and tests for downloading global hourly single-level and pressure-level GRIB datasets from the Copernicus Climate Data Store (CDS).

## Project Structure

```text
configs/
  onboarding.yaml        # Placeholder config (currently empty)
datasets/                # ERA5 ingestion output directory
outputs/                 # Empty outputs directory
scripts/
  ingest_era5.py         # Hourly ERA5 CDS downloader (2017-2026)
  test_ingest.py         # Unit tests and optional live CDS smoke test
ingest_intructions.md    # Detailed setup, CDS credentials, and HPC batch guide
requirements.txt         # Core Python dependencies
```

## Setup

Run commands from the repository root.

1. Create and activate a virtual environment:

   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```

   On Linux/macOS:

   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```

2. Install the project dependencies and the ingestion/test packages (`cdsapi` and `pytest` are not in `requirements.txt`):

   ```bash
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
   
   ```

3. For real downloads (and the live smoke test), configure your CDS API credentials in `~/.cdsapirc` (or `CDSAPI_URL` / `CDSAPI_KEY` environment variables) and accept the terms on the CDS portal for:
   - `reanalysis-era5-single-levels`
   - `reanalysis-era5-pressure-levels`

See [ingest_intructions.md](ingest_intructions.md) for full CDS credential setup and HPC Slurm submission instructions.

## ERA5 Ingestion (`scripts/ingest_era5.py`)

`scripts/ingest_era5.py` downloads hourly ERA5 reanalysis data in 1-year outer chunks (default: `2017`–`2026`). With the default `split_pressure_by_month=True`, files are written under `datasets/` at the repository root:

- Single levels: `datasets/single_levels/era5_single_<YEAR>.grib`
- Pressure levels: `datasets/pressure_levels/<YEAR>/era5_pressure_<YEAR>_<MM>.grib`

### Included Variables and Levels

- **Single-level variables (`SINGLE_VARS`):** `10m_u_component_of_wind`, `10m_v_component_of_wind`, `2m_dewpoint_temperature`, `2m_temperature`, `mean_sea_level_pressure`, `sea_surface_temperature`, `surface_pressure`, `total_precipitation`
- **Pressure-level variables (`PRESSURE_VARS`):** `geopotential`, `specific_humidity`, `temperature`, `u_component_of_wind`, `v_component_of_wind`, `vertical_velocity`
- **Pressure levels (`PRESSURE_LEVELS_13`, hPa):** `50`, `100`, `150`, `200`, `250`, `300`, `400`, `500`, `600`, `700`, `850`, `925`, `1000`

### Key Behavior

- **Idempotent resume:** Existing non-empty `.grib` files are skipped automatically.
- **Atomic writes:** Downloads write to `.grib.part` and rename to `.grib` only after completion.
- **Dry run & customization:** `ingest_era5_yearly(...)` supports `dry_run=True`, `area=[North, West, South, East]`, custom year/month/day/hour subsets, and `split_pressure_by_month=False`.

Do not run the full multi-year global download interactively on an HPC login node; submit it as a batch job as described in [ingest_intructions.md](ingest_intructions.md).

## Running Tests (`scripts/test_ingest.py`)

Run non-live unit and dry-run tests from the repository root (requires `cdsapi` and `pytest` installed in the active environment):

```bash
pytest -q -m "not live"
```

Optional live smoke test (downloads one day, `00:00` and `06:00`, for a small bounding box `[25.0, 65.0, 5.0, 85.0]` in 2024; requires working CDS credentials):

```bash
pytest -q -m live
```
