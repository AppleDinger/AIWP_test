# Offline HPC Download & Transfer Specification (`AIWP_test`)

Workflow: **Stage 1** runs on an internet-connected **Institute PC** (ideally Linux matching the HPC's Python & CUDA versions) to download all wheels, models, and ERA5 data into the repo folder. **Stage 2** transfers the populated `AIWP_test/` folder to the **air-gapped HPC**.

---

## Stage 1 — Download on Institute PC (Internet-Connected)

1. **Clone & prepare credentials:**
   - Configure CDS API key via `~/.cdsapirc` or `.env` (`CDSAPI_KEY=<36-char-key>`), or enter it in the GUI popup when prompted.
   - Accept CDS Terms of Use for `reanalysis-era5-single-levels` and `reanalysis-era5-pressure-levels`.
   ```bash
   git clone -b HPC_ready https://github.com/AppleDinger/AIWP_test.git
   cd AIWP_test
   ```

2. **Download Python wheelhouse, GraphCast model(s), stats & 2-day demo:**
   ```bash
   python scripts/download_setup_bundle.py
   ```
   - Opens a GUI to select GraphCast model(s) (`0` = **ALL**, or pick specific models) and JAX target (`jax[cuda12]` or `jax[cpu]`).
   - Skips existing files on reruns and reports `[PASS] ALL SETUP DOWNLOADS COMPLETE`.

3. **Download ERA5 archive year-by-year (Single + Pressure levels):**
   ```bash
   python scripts/download_era5_yearly.py
   ```
   - Opens a GUI loop to select each year (`2017–2026`); click **Done (0)** when finished.

*(All scripts auto-fallback to terminal prompts if no display is available, or pass `--no-gui`.)*

---

## Stage 2 — Transfer & Run on Air-Gapped HPC

1. **Transfer** the entire `AIWP_test/` directory (containing `wheelhouse/`, `outputs/gc_cache/`, and `datasets/`) to the HPC.
2. **Install offline** from `wheelhouse/` (load HPC modules like `eccodes` / `cuda` first if needed; `--no-deps` prevents GitHub URL lookups for `gdm-xarray-jax` since all dependencies are already in `wheelhouse/`):
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   python -m pip install --no-index --no-deps wheelhouse/*.whl
   ```
3. **Verify offline:**
   ```bash
   pytest -q -m "not live"
   python scripts/run_graphcast_poc.py --year 2024 --month 01 --day1 01 --day2 02 --steps 4
   ```
4. **Run multi-day / multi-year Evaluation Study (`ddmmyy-ddmmyy`):**
   ```bash
   python scripts/run_eval_study.py
   ```
   - Auto-detects available GPUs and opens a GUI (or terminal prompts on headless nodes) for date range, model (`operational` 0.25° for H100 or `small` 1.0°), forecast horizon `x` days (default `10`), GPU batch size, and multi-GPU/Slurm parallelism.
   - Outputs CSV, JSON summary, static PNG, and offline interactive HTML (`outputs/eval_study_*_interactive.html`).

---

## Files Downloaded into `AIWP_test/`

- **`wheelhouse/*.whl`**: `requirements.txt` (`numpy`, `xarray`, `cfgrib`, `eccodes`, `netCDF4`, `matplotlib`, `cdsapi`, `pytest`) + `gcsfs`, `dm-haiku`, `jax[cuda12]`/`jax[cpu]`, `weathernext`, `gdm-xarray-jax`
- **`outputs/gc_cache/` (from `gs://dm_graphcast`)**:
  - Selected `.npz` model(s): `GraphCast_small` (1.0°, 13 levels), `GraphCast` (0.25°, 37 levels), `GraphCast_operational` (0.25°, 13 levels)
  - Stats & template: `diffs_stddev_by_level.nc`, `mean_by_level.nc`, `stddev_by_level.nc`, `source-era5_date-2022-01-01_res-1.0_levels-13_steps-01.nc`
- **`outputs/gc_cache/era5_2day/` (from CDS)**: `era5_single_2024_01_01_02.grib`, `era5_pressure_2024_01_01_02.grib`
- **`datasets/` (from CDS, `2017–2026`)**:
  - `datasets/single_levels/era5_single_<YEAR>.grib` (`10u`, `10v`, `2d`, `2t`, `msl`, `sst`, `sp`, `tp`, hourly)
  - `datasets/pressure_levels/<YEAR>/era5_pressure_<YEAR>_<MM>.grib` (`z`, `q`, `t`, `u`, `v`, `w`, 13 levels `50..1000` hPa, hourly)
