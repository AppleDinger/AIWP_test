# ERA5 & GraphCast Workspace (`AIWP_test`)

Repository: [https://github.com/AppleDinger/AIWP_test](https://github.com/AppleDinger/AIWP_test)

An offline-ready pipeline for downloading ERA5 reanalysis data, validating GRIB-to-GraphCast schemas, running `GraphCast_small` PoC forecasts, and evaluating pre-trained GraphCast models (`GraphCast_small` and `GraphCast_operational`) against ERA5 truth on air-gapped HPC clusters.

## Documentation Guides

- **Download & Offline HPC Transfer:** [`download_specs.md`](download_specs.md) — Institute PC wheelhouse, GraphCast models, monthly/parallel ERA5 CDS downloads, `era5_tracking.json` tracker, and HPC transfer steps.
- **HPC Execution & Outputs:** [`hpc_instructions.md`](hpc_instructions.md) — air-gapped HPC setup (`/home/user/vssamy/model_2026`), offline wheel install, Slurm batch job, and output storage.
- **Running Models, Evaluation & Utilities:** [`run_model.md`](run_model.md) — running tests, subsampling hourly GRIBs to 6-hourly, schema validation, `GraphCast_small` PoC, and `run_eval_study.py`.
- **Google Colab & Zarr Prep:** [`graphcast_infer_instructions.md`](graphcast_infer_instructions.md) — Colab T4 GPU notebook walkthrough, Zarr conversion plan, and NOAA reference notes.

---

## Basic Setup

Clone the repository and run commands from the repository root (VS Code defaults to `cmd` on Windows):

```cmd
git clone https://github.com/AppleDinger/AIWP_test
cd AIWP_test
```

1. **Create and activate a virtual environment:**

   Windows (`cmd`):
   ```cmd
   python -m venv .venv
   .venv\Scripts\activate.bat
   ```

   Linux / HPC (`bash`):
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```

2. **Install dependencies:**

   Online (Institute PC / local dev):
   ```cmd
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
   ```

   Offline (air-gapped HPC from pre-downloaded `wheelhouse/`):
   ```bash
   python -m pip install --no-index --no-deps wheelhouse/*.whl
   ```

3. **CDS API credentials (for ERA5 downloads):** Configure `~/.cdsapirc` or `.env` (`CDSAPI_KEY=<36-char-key>`) and accept CDS terms for `reanalysis-era5-single-levels` and `reanalysis-era5-pressure-levels`. See [`download_specs.md`](download_specs.md) for all download commands.

---

## Project Structure

```text
datasets/                          # Immutable raw ERA5 GRIB output directory
outputs/                           # Model cache (gc_cache/), predictions, metrics & plots
wheelhouse/                        # Offline Linux/local Python wheels for air-gapped HPC
scripts/
  download_common.py               # Shared GUI/terminal, GCS, ERA5 CDS, and credential helpers
  download_setup_bundle.py         # Stage 1: Wheelhouse, GraphCast models, stats & 2-day demo
  submit_cds_year.py               # Stage 1: Submit all missing monthly CDS requests for a year
  download_era5_yearly.py          # Stage 1: Interactive month-by-month ERA5 downloader
  track_era5.py                    # GUI/CLI tracker for downloaded & transferred months (era5_tracking.json)
  hourly_to_six_hourly.py          # One-off utility to subsample existing hourly GRIBs to 6-hourly
  inspect_grib_schema.py           # GRIB-to-GraphCast schema bridge & validator
  run_graphcast_poc.py             # GraphCast_small (1.0 deg) single-case inference PoC
  run_eval_study.py                # Stage 2: ddmmyy-ddmmyy parallel Prediction vs Truth study
  test_graphcast_bridge.py         # Offline smoke tests for schema bridge
GRAPHCAST_POC.ipynb                # Colab / VS Code notebook for GraphCast_small PoC
download_specs.md                  # Offline HPC download & transfer specification
run_model.md                       # Model execution, evaluation study & utility guide
graphcast_infer_instructions.md    # Colab PoC, Zarr prep & NOAA reference guide
requirements.txt                   # Core Python dependencies for GRIB, CDS, and tests
```

---

## Models, Training Data, Inputs & Outputs

### Pre-trained GraphCast Checkpoints (`outputs/gc_cache/`)

Downloaded from DeepMind's public GCS bucket (`gs://dm_graphcast/params/`) via `scripts/download_setup_bundle.py`:

| Model | Pre-training Data & Period | Resolution | Pressure Levels | Mesh | Precipitation Mode | Workspace Usage |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`GraphCast_small`** | **ERA5** reanalysis (`1979–2015`, 6-hourly) | `1.0°` (`181 × 360`) | `13` (`50..1000` hPa) | `2to5` | Input & Output | `run_graphcast_poc.py`, `run_eval_study.py --model small` |
| **`GraphCast_operational`** | **ERA5** (`1979–2017`) + **ECMWF HRES** operational analysis (`2016–2021`, 6-hourly) | `0.25°` (`721 × 1440`) | `13` (`50..1000` hPa) | `2to6` | Output only | `run_eval_study.py --model operational` *(default)* |
| **`GraphCast`** | **ERA5** reanalysis (`1979–2017`, 6-hourly) | `0.25°` (`721 × 1440`) | `37` | `2to6` | Input & Output | Downloadable via `download_setup_bundle.py` *(requires 37-level data)* |

- **Model Training Data Summary:**
  - DeepMind checkpoints are pre-trained autoregressively on 6-hourly global atmospheric states from **ERA5** (`1979–2015` / `1979–2017`) and, for `GraphCast_operational`, fine-tuned on **ECMWF HRES** (`1979–2021` combined).
  - Normalization uses DeepMind's pre-computed global per-level statistics (`mean_by_level.nc`, `stddev_by_level.nc`, `diffs_stddev_by_level.nc`) via `InputsAndResiduals`.
  - This repository downloads **ERA5 (`2017–2026`)** from Copernicus CDS as an out-of-sample evaluation & fine-tuning dataset (13 pressure levels matching `GraphCast_small` and `GraphCast_operational`).

### Model Inputs, Static Fields & Forcings

All models take **2 consecutive 6-hourly atmospheric states** (`[t - 6h, t]`, relative coordinates `[-6h, 0h]`):

- **Surface / Single-level inputs (`SINGLE_VAR_MAP`):** `2m_temperature` (`t2m`), `10m_u_component_of_wind` (`u10`), `10m_v_component_of_wind` (`v10`), `mean_sea_level_pressure` (`msl`), and `total_precipitation_6hr` (6-hour accumulated `tp` over `(t - 5h .. t]`; used as input & output in `GraphCast_small`/`GraphCast`, and output/target only in `GraphCast_operational`).
  *(Additional single-level ERA5 variables `2m_dewpoint_temperature`, `surface_pressure`, and `sea_surface_temperature` are archived in `datasets/` for fine-tuning experiments.)*
- **Pressure-level inputs (`PRESSURE_VAR_MAP`, 13 levels):** `geopotential` (`z`), `specific_humidity` (`q`), `temperature` (`t`), `u_component_of_wind` (`u`), `v_component_of_wind` (`v`), `vertical_velocity` (`w`).
- **Static fields (from DeepMind's template, interpolated to `0.25°` for `operational`):** `geopotential_at_surface`, `land_sea_mask`.
- **Dynamic forcing (computed per timestep for inputs and rollout targets via `data_utils.add_tisr_var`):** `toa_incident_solar_radiation`.

### Model Outputs & Features

- **Autoregressive `+6h` rollout:** Executes in `bfloat16` (`Bfloat16Cast`) with `gradient_checkpointing=True` via `rollout.chunked_prediction`, predicting all 5 surface and 6 pressure-level variables across 13 levels at `+06h`, `+12h`, ... up to `lead_steps × 6h`.
- **PoC outputs (`run_graphcast_poc.py`):** `outputs/graphcast_poc_pred.nc`, per-step RMSE (`t2m`, `msl`, `z500`), and 3-panel plot `outputs/graphcast_poc_t2m.png`.
- **Evaluation study outputs (`run_eval_study.py`):** Supports multi-GPU auto-sharding, Slurm array sharding (`--num-shards`, `--shard-id`), batched GPU inference (`--batch-size`), and pre-flight verification (`--check-only`); saves `eval_study_<range>_results.csv`, `_summary.json`, `_timeseries.png`, and offline interactive HTML (`eval_study_<range>_interactive.html` with smoothing, window cropping, and RMSE threshold highlighting).

---

## ERA5 Dataset Schema (`datasets/`)

ERA5 data (`2017`–`2026`) is downloaded at **6-hourly** resolution (`00:00`, `06:00`, `12:00`, `18:00` UTC — ~6× smaller than hourly) under `datasets/`:

- Single levels: `datasets/single_levels/<YEAR>/era5_single_<YEAR>_<MM>.grib` *(or `datasets/single_levels/era5_single_<YEAR>.grib`)*
- Pressure levels: `datasets/pressure_levels/<YEAR>/era5_pressure_<YEAR>_<MM>.grib`

*(Note: The 2-day PoC demo in `outputs/gc_cache/era5_2day/` keeps hourly single-level data so `GraphCast_small` computes exact 6-hour `tp` sums; `GraphCast_operational` uses precipitation as output-only so 6-hourly single-level inputs are exact.)*

### Included Variables and Levels

- **Single-level variables (`SINGLE_VARS`):** `10m_u_component_of_wind`, `10m_v_component_of_wind`, `2m_dewpoint_temperature`, `2m_temperature`, `mean_sea_level_pressure`, `sea_surface_temperature`, `surface_pressure`, `total_precipitation`
- **Pressure-level variables (`PRESSURE_VARS`):** `geopotential`, `specific_humidity`, `temperature`, `u_component_of_wind`, `v_component_of_wind`, `vertical_velocity`
- **Pressure levels (`PRESSURE_LEVELS_13`, hPa):** `50`, `100`, `150`, `200`, `250`, `300`, `400`, `500`, `600`, `700`, `850`, `925`, `1000`

### Key Behavior

- **Idempotent resume & tracking:** Existing non-empty `.grib` files (both full-year `era5_single_<YEAR>.grib` and monthly files) and entries marked downloaded/transferred in `era5_tracking.json` are skipped automatically.
- **Thread-safe atomic writes:** Downloads write to `.grib.part` and rename atomically to `.grib` on completion; concurrent worker updates to `era5_tracking.json` are lock-protected.
- **GUI + headless fallback:** Stage 1/2 interactive scripts open a Tkinter GUI on desktop and fall back to terminal prompts (or `--no-gui`) on headless HPC nodes.
