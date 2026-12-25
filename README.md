# ERA5 Ingestion & GraphCast Workspace

## **NOTE for Downloader (Offline HPC Setup — Read First)**

> **IMPORTANT: INSTITUTE PC -> OFFLINE HPC WORKFLOW — READ [`download_specs.md`](download_specs.md) FIRST.**
>
> **On the internet-connected Institute PC (all prompts open in a simple GUI, with terminal fallback):**
>
> **1. Download Python wheels, GraphCast model(s) (`0` = all), stats, and the 2-day demo dataset first:**
>
> ```cmd
> python scripts\download_setup_bundle.py
> ```
>
> **2. Download 1-year ERA5 data (monthly single + pressure GRIBs, with deduplication & tracking):**
> - **Parallel year submitter:** `python scripts\submit_cds_year.py` *(or `--no-gui --year 2017`)*
> - **One month at a time (200 GB -> 5 TB drive):** `python scripts\download_era5_yearly.py` *(or `--no-gui`)*
> - **Track Downloaded / Transferred (`era5_tracking.json`, outside `datasets/`):** `python scripts\track_era5.py` *(or `--no-gui --year 2017`)*
>
> **3. Transfer the populated `AIWP_test/` folder to the air-gapped HPC, install offline from `wheelhouse/`, and run the evaluation study (`python scripts\run_eval_study.py`). See [`download_specs.md`](download_specs.md).**

---

This repository contains the ERA5 reanalysis download & tracking pipeline, GRIB-to-GraphCast schema validation bridge, GraphCast inference proof-of-concept (PoC), and multi-window evaluation study.

## Setup

Run commands from the repository root (Windows `cmd` is used below; VS Code defaults to `cmd` on Windows).

1. Create and activate a virtual environment:

   Windows (`cmd`):

   ```cmd
   python -m venv .venv
   .venv\Scripts\activate.bat
   ```

   Linux/macOS (`bash`):

   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```

2. Install the project dependencies:

   ```cmd
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
   ```

   On an air-gapped HPC using the pre-downloaded `wheelhouse/`:

   ```bash
   python -m pip install --no-index --no-deps wheelhouse/*.whl
   ```

3. For real CDS downloads, configure `~/.cdsapirc` (or `CDSAPI_URL` / `CDSAPI_KEY` in `.env`) and accept the CDS terms for:
   - `reanalysis-era5-single-levels`
   - `reanalysis-era5-pressure-levels`

See [download_specs.md](download_specs.md) for the offline HPC setup and ERA5 download workflow, and [graphcast_infer_instructions.md](graphcast_infer_instructions.md) for Colab/Linux GraphCast setup.

## Script Running Commands

Run from the repository root with the virtual environment activated (Windows `cmd` syntax):

1. **Stage 1 — Download offline setup bundle (Linux wheels, GraphCast models, stats & 2-day demo):**

   ```cmd
   python scripts\download_setup_bundle.py
   python scripts\download_setup_bundle.py --models 0 --target-os "Linux x86_64 (HPC)" --python-version 3.11 --jax-target jax[cuda12]
   python scripts\download_setup_bundle.py --models 1 --dry-run
   ```

2. **Stage 1 — Download ERA5 monthly GRIBs & track progress (hourly single levels + 6-hourly pressure levels):**

   ```cmd
   :: Option A: Submit all missing months for a year concurrently (default --workers 6)
   python scripts\submit_cds_year.py
   python scripts\submit_cds_year.py --no-gui --year 2017 --workers 6
   python scripts\submit_cds_year.py --no-gui --year 2017 --dry-run

   :: Option B: Interactive month-by-month downloader (200 GB SSD -> 5 TB drive staging)
   python scripts\download_era5_yearly.py
   python scripts\download_era5_yearly.py --no-gui --dry-run

   :: Track downloaded & transferred months in era5_tracking.json (outside datasets\)
   python scripts\track_era5.py
   python scripts\track_era5.py --no-gui --year 2017
   python scripts\track_era5.py --sync
   python scripts\track_era5.py --year 2017 --month 02 --kind pressure --transferred
   ```

3. **Validate & bridge a downloaded GRIB pair:**

   ```cmd
   python scripts\inspect_grib_schema.py --single datasets\single_levels\era5_single_2024.grib --pressure datasets\pressure_levels\2024\era5_pressure_2024_01.grib --target-deg 1.0 --out-nc outputs\bridged_sample_1deg.nc
   ```

4. **Run the `GraphCast_small` PoC (Colab T4 GPU, Linux/WSL2, or offline HPC):**

   ```cmd
   python scripts\run_graphcast_poc.py --year 2024 --month 01 --day1 01 --day2 02 --steps 4
   ```

   To reuse pre-downloaded GRIBs without contacting CDS (or test with DeepMind's sample NetCDF):

   ```cmd
   python scripts\run_graphcast_poc.py --single-grib <path_to_single.grib> --press-grib <path_to_pressure.grib> --steps 4
   python scripts\run_graphcast_poc.py --sample-only --steps 4
   ```

5. **Stage 2 — Run the multi-window Evaluation Study (Prediction vs ERA5 Truth):**

   ```cmd
   python scripts\run_eval_study.py
   python scripts\run_eval_study.py --no-gui
   python scripts\run_eval_study.py --range 010117-311217 --days 10 --model operational --batch-size 2 --check-only
   python scripts\run_eval_study.py --range 010117-311217 --days 10 --model operational --batch-size 2
   ```

   *(Outputs CSV, JSON summary, static PNG timeseries, and offline interactive HTML `outputs\eval_study_*_interactive.html`. Supports `--stride-days` and Slurm array sharding via `--num-shards` / `--shard-id`.)*

6. **Run offline schema-bridge smoke tests:**

   ```cmd
   pytest -q
   ```

## Project Structure

```text
datasets/                          # Immutable raw ERA5 GRIB output directory
outputs/                           # PoC predictions, bridged NetCDFs, and plots
scripts/
  download_common.py               # Shared GUI/terminal, GCS, ERA5 CDS, and credential helpers
  download_setup_bundle.py         # Stage 1: Wheelhouse, GraphCast models, stats & 2-day demo
  submit_cds_year.py               # Stage 1: Submit all missing monthly CDS requests for a year
  download_era5_yearly.py          # Stage 1: Interactive month-by-month ERA5 downloader
  track_era5.py                    # GUI/CLI tracker for downloaded & transferred months (era5_tracking.json)
  inspect_grib_schema.py           # GRIB-to-GraphCast schema bridge & validator
  run_graphcast_poc.py             # GraphCast_small (1.0 deg) single-case inference PoC
  run_eval_study.py                # Stage 2: ddmmyy-ddmmyy parallel Prediction vs Truth study
  test_graphcast_bridge.py         # Offline smoke tests for schema bridge
GRAPHCAST_POC.ipynb                # Colab / VS Code notebook for GraphCast_small PoC
download_specs.md                  # Concise offline HPC download & transfer specs
graphcast_infer_instructions.md    # GraphCast PoC, schema bridge, and Zarr prep guide
requirements.txt                   # Python dependencies for ingestion, GRIB, and tests
```

## ERA5 Dataset Schema (`datasets/`)

ERA5 reanalysis data (default years `2017`–`2026`) is downloaded via `scripts/submit_cds_year.py` (parallel year submitter) or `scripts/download_era5_yearly.py` (month-by-month staging) under `datasets/`:

- Single levels (**hourly**, `00:00`–`23:00` UTC so `total_precipitation_6hr` can sum 6 hourly `tp` steps): `datasets/single_levels/<YEAR>/era5_single_<YEAR>_<MM>.grib` *(or `datasets/single_levels/era5_single_<YEAR>.grib`)*
- Pressure levels (**6-hourly**, `00:00`, `06:00`, `12:00`, `18:00` UTC — ~75% smaller total dataset): `datasets/pressure_levels/<YEAR>/era5_pressure_<YEAR>_<MM>.grib`

### Included Variables and Levels

- **Single-level variables (`SINGLE_VARS`):** `10m_u_component_of_wind`, `10m_v_component_of_wind`, `2m_dewpoint_temperature`, `2m_temperature`, `mean_sea_level_pressure`, `sea_surface_temperature`, `surface_pressure`, `total_precipitation`
- **Pressure-level variables (`PRESSURE_VARS`):** `geopotential`, `specific_humidity`, `temperature`, `u_component_of_wind`, `v_component_of_wind`, `vertical_velocity`
- **Pressure levels (`PRESSURE_LEVELS_13`, hPa):** `50`, `100`, `150`, `200`, `250`, `300`, `400`, `500`, `600`, `700`, `850`, `925`, `1000`

### Key Behavior

- **Idempotent resume & tracking:** Existing non-empty `.grib` files (both full-year `era5_single_<YEAR>.grib` and monthly files) and entries marked downloaded/transferred in `era5_tracking.json` are skipped automatically.
- **Thread-safe atomic writes:** Downloads write to `.grib.part` and rename atomically to `.grib` on completion; concurrent worker updates to `era5_tracking.json` are lock-protected.
