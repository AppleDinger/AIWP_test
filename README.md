# ERA5 Ingestion & GraphCast Workspace

## **NOTE for Downloader (Offline HPC Setup — Read First)**

> **IMPORTANT: INSTITUTE PC -> OFFLINE HPC WORKFLOW — READ [`download_specs.md`](download_specs.md) FIRST.**
>
> **On the internet-connected Institute PC (all prompts open in a simple GUI, with terminal fallback):**
>
> **1. Download Python wheels, GraphCast model(s) (`0` = all), stats, and the 2-day demo dataset first:**
>
> ```bash
> python scripts/download_setup_bundle.py
> ```
>
> **2. Download 1-year ERA5 data (monthly single + pressure GRIBs, with deduplication & tracking):**
> - **Parallel year submitter:** `python scripts/submit_cds_year.py` *(or `--no-gui --year 2017`)*
> - **One month at a time (200 GB -> 5 TB drive):** `python scripts/download_era5_yearly.py` *(or `--no-gui`)*
> - **Track Downloaded / Transferred (`era5_tracking.json`, outside `datasets/`):** `python scripts/track_era5.py` *(or `--no-gui --year 2017`)*
>
> **3. Transfer the populated `AIWP_test/` folder to the air-gapped HPC, install offline from `wheelhouse/`, and run the evaluation study (`python scripts/run_eval_study.py`). See [`download_specs.md`](download_specs.md).**

---

This repository contains the ERA5 reanalysis ingestion pipeline, GRIB-to-GraphCast schema validation bridge, and a low-resolution GraphCast inference proof-of-concept (PoC).

## Project Structure

```text
configs/
  onboarding.yaml                  # Placeholder config (currently empty)
datasets/                          # Immutable raw ERA5 GRIB output directory
outputs/                           # PoC predictions, bridged NetCDFs, and plots
scripts/
  download_common.py               # Shared GUI/terminal, GCS, and CDS credential helpers
  download_setup_bundle.py         # Stage 1: Wheelhouse, GraphCast models, stats & 2-day demo
  submit_cds_year.py               # Stage 1: Submit all missing monthly CDS requests for a year
  download_era5_yearly.py          # Stage 1: Interactive month-by-month ERA5 downloader
  track_era5.py                    # GUI/CLI tracker for downloaded & transferred months (era5_tracking.json)
  download_all_offline.py          # Legacy single-shot offline bundle downloader
  ingest_era5.py                   # Hourly ERA5 CDS downloader (2017-2026)
  test_ingest.py                   # Unit tests and optional live CDS smoke test
  inspect_grib_schema.py           # GRIB-to-GraphCast schema bridge & validator
  run_graphcast_poc.py             # GraphCast_small (1.0 deg) single-case inference PoC
  run_eval_study.py                # Stage 2: ddmmyy-ddmmyy parallel Prediction vs Truth study
  test_graphcast_bridge.py         # Offline smoke tests for schema bridge
GRAPHCAST_POC.ipynb                # Colab / VS Code notebook for GraphCast_small PoC
download_specs.md                  # Concise offline HPC download & transfer specs
ingest_intructions.md              # Detailed CDS setup, ingestion, and HPC batch guide
graphcast_infer_instructions.md    # GraphCast PoC, schema bridge, and Zarr prep guide
requirements.txt                   # Python dependencies for ingestion, GRIB, and tests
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

2. Install the project dependencies:

   ```bash
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
   ```

3. For real CDS downloads (and the live smoke test), configure `~/.cdsapirc` (or `CDSAPI_URL` / `CDSAPI_KEY`) and accept the CDS terms for:
   - `reanalysis-era5-single-levels`
   - `reanalysis-era5-pressure-levels`

See [ingest_intructions.md](ingest_intructions.md) for CDS credential setup and HPC Slurm submission, and [graphcast_infer_instructions.md](graphcast_infer_instructions.md) for Colab/Linux GraphCast setup.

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

## GraphCast Schema Bridge & Inference PoC

1. **Validate & bridge a downloaded GRIB pair:**

   ```bash
   python scripts/inspect_grib_schema.py \
     --single datasets/single_levels/era5_single_2024.grib \
     --pressure datasets/pressure_levels/2024/era5_pressure_2024_01.grib \
     --target-deg 1.0 \
     --out-nc outputs/bridged_sample_1deg.nc
   ```

2. **Run the `GraphCast_small` PoC (Colab T4 GPU, Linux/WSL2, or offline HPC):**

   ```bash
   python scripts/run_graphcast_poc.py --steps 4
   ```

   To reuse pre-downloaded GRIBs without contacting CDS:

   ```bash
   python scripts/run_graphcast_poc.py --single-grib <path_to_single.grib> --press-grib <path_to_pressure.grib> --steps 4
   ```

## Offline / Air-Gapped HPC Bundle

If the target HPC has no outbound internet access, see [download_specs.md](download_specs.md) and run the one-shot bundle script on an internet-connected machine:

```bash
python scripts/download_all_offline.py
```

This downloads the Python wheelhouse (`wheelhouse/`), `GraphCast_small` weights/stats (`outputs/gc_cache/`), 2-day demo GRIBs (`outputs/gc_cache/era5_2day/`), and the 2017–2026 ERA5 archive (`datasets/`), skipping any already-downloaded files and printing `[PASS] ALL DOWNLOADS COMPLETE` when verified.

See [graphcast_infer_instructions.md](graphcast_infer_instructions.md) for full details, Zarr merge planning, and NOAA reference notes.

## Running Tests

Run offline unit and schema-bridge smoke tests from the repository root:

```bash
pytest -q -m "not live"
```

Optional live CDS smoke test (downloads one day, `00:00` and `06:00`, for bounding box `[25.0, 65.0, 5.0, 85.0]` in 2024; requires valid CDS credentials):

```bash
pytest -q -m live
```
