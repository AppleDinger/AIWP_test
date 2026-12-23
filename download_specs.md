# Offline HPC Download Specification (`AIWP_test`)

## 1. Instructions

### Step A — Download Setup Bundle & Models First (on an internet-connected Linux machine matching HPC Python/CUDA)
1. Configure CDS credentials (`~/.cdsapirc` or `.env` with `CDSAPI_KEY=<key>`, or enter at the prompt) and accept the CDS Terms of Use for `reanalysis-era5-single-levels` and `reanalysis-era5-pressure-levels`.

2. Clone the repo and download the Python wheels, GraphCast model(s), normalization stats, and 2-day demo dataset:
   ```bash
   git clone -b HPC_ready https://github.com/AppleDinger/AIWP_test.git
   cd AIWP_test
   python scripts/download_setup_bundle.py
   ```
   - Prompts you to select GraphCast model(s) (`0` downloads **all** available models; `1,2,...` picks specific models).
   - Skips existing files on reruns and prints `[PASS] ALL SETUP DOWNLOADS COMPLETE`.
   - *(Optional: `--jax-target jax[cpu]` for CPU-only nodes.)*

### Step B — Download Multi-Year ERA5 Archive Year-by-Year (Single + Pressure Levels)
Run the interactive year-by-year downloader (loops after each year; enter `0` to stop):
```bash
python scripts/download_era5_yearly.py
```
- Enter a year (e.g., `2024`) to download that year's single-level + 12 monthly pressure-level GRIBs into `datasets/`, skipping any existing files.
- Enter `0` when done to verify downloaded years and exit.

### Step C — Transfer & Run on Offline HPC
1. Copy the entire `AIWP_test/` directory (which now contains `wheelhouse/`, `outputs/gc_cache/`, and `datasets/`) to the HPC.

2. Load system modules if needed (e.g., `eccodes`, `cuda`), then install offline from `wheelhouse/` (`--no-deps` avoids GitHub URL lookups for `gdm-xarray-jax` since all dependencies are already in `wheelhouse/`):
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   python -m pip install --no-index --no-deps wheelhouse/*.whl
   ```
   
3. Verify offline:
   ```bash
   pytest -q -m "not live"
   python scripts/run_graphcast_poc.py --year 2024 --month 01 --day1 01 --day2 02 --steps 4
   ```

---

## 2. Files Downloaded

### Python Wheelhouse (`wheelhouse/*.whl`)
- `requirements.txt`: `numpy`, `xarray`, `cfgrib`, `eccodes`, `netCDF4`, `matplotlib`, `cdsapi`, `pytest`
- ML / GraphCast stack: `gcsfs`, `dm-haiku`, `jax[cuda12]` (or `jax[cpu]`), `weathernext` (`git+https://github.com/google-deepmind/graphcast.git`), `gdm-xarray-jax`

### GraphCast Models, Stats & Template (`outputs/gc_cache/`, from `gs://dm_graphcast`)
- Models (selectable via prompt; `0` = all):
  - `GraphCast_small - ERA5 1979-2015 - resolution 1.0 - pressure levels 13 - mesh 2to5 - precipitation input and output.npz`
  - `GraphCast - ERA5 1979-2017 - resolution 0.25 - pressure levels 37 - mesh 2to6 - precipitation input and output.npz`
  - `GraphCast_operational - ERA5-HRES 1979-2021 - resolution 0.25 - pressure levels 13 - mesh 2to6 - precipitation output only.npz`
- Stats & sample template (always downloaded):
  - `diffs_stddev_by_level.nc`
  - `mean_by_level.nc`
  - `stddev_by_level.nc`
  - `source-era5_date-2022-01-01_res-1.0_levels-13_steps-01.nc`

### 2-Day `1.0°` ERA5 Demo Dataset (`outputs/gc_cache/era5_2day/`, from CDS)
- `era5_single_2024_01_01_02.grib` (`10u`, `10v`, `2t`, `msl`, `tp`, hourly)
- `era5_pressure_2024_01_01_02.grib` (`z`, `q`, `t`, `u`, `v`, `w`, 13 levels `50..1000` hPa, hourly)

### 10-Year ERA5 Tuning Dataset (`datasets/`, `2017–2026`, from CDS)
- `datasets/single_levels/era5_single_<YEAR>.grib` (`2017`–`2026`, 10 files: `10u`, `10v`, `2d`, `2t`, `msl`, `sst`, `sp`, `tp`, hourly)
- `datasets/pressure_levels/<YEAR>/era5_pressure_<YEAR>_<MM>.grib` (`2017`–`2026`, `01`–`12`, 120 files: `z`, `q`, `t`, `u`, `v`, `w`, 13 levels `50..1000` hPa, hourly)
