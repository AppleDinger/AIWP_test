# Offline HPC Download Specification (`AIWP_test`)

## 1. Instructions

### Step A — Download Everything (on an internet-connected Linux machine matching HPC Python/CUDA)
1. Configure CDS credentials (`~/.cdsapirc` with `url: https://cds.climate.copernicus.eu/api` and `key: <YOUR_CDS_API_KEY>`) and accept the CDS Terms of Use for `reanalysis-era5-single-levels` and `reanalysis-era5-pressure-levels`.

2. Clone the repo and run the all-in-one downloader (skips any already-downloaded files on reruns, and verifies everything at the end):
   ```bash
   git clone -b HPC_ready https://github.com/AppleDinger/AIWP_test.git
   cd AIWP_test
   python scripts/download_all_offline.py
   ```
   *(Optional flags: `--jax-target jax[cpu]` for CPU-only nodes; `--skip-10yr` to skip the 10-year archive.)*

3. Wait until it prints:
   ```text
   [PASS] ALL DOWNLOADS COMPLETE
   ```

### Step B — Transfer & Run on Offline HPC
1. Copy the entire `AIWP_test/` directory (which now contains `wheelhouse/`, `outputs/gc_cache/`, and `datasets/`) to the HPC.

2. Load system modules if needed (e.g., `eccodes`, `cuda`), then install offline from `wheelhouse/`:
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   python -m pip install --no-index --find-links=wheelhouse -r requirements.txt
   python -m pip install --no-index --find-links=wheelhouse gcsfs dm-haiku "jax[cuda12]" weathernext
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

### GraphCast_small Model & Stats (`outputs/gc_cache/`, from `gs://dm_graphcast`)
- `GraphCast_small - ERA5 1979-2015 - resolution 1.0 - pressure levels 13 - mesh 2to5 - precipitation input and output.npz`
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
