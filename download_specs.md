# Offline HPC Download & Transfer Specification (`AIWP_test`)

Workflow: **Step 0** checks the HPC's OS, Python, and CUDA versions. **Stage 1** runs on your internet-connected **Windows 11 / Institute PC** to cross-download the Linux wheels, models, and ERA5 data into `AIWP_test/`. **Stage 2** transfers `AIWP_test/` to the **air-gapped HPC**.

---

## Step 0 — Check Versions on the HPC First

Run these commands on an **HPC GPU node** (or login node + `sinfo` for GPU nodes) and note the outputs:

```bash
uname -s -m          # OS & Arch (e.g. Linux x86_64 or Linux aarch64)
python3 --version    # Python version (e.g. Python 3.11.x — or check module avail python)
nvidia-smi           # GPU count, model, and CUDA Version (top-right, e.g. CUDA Version: 12.4)
module avail cuda eccodes 2>&1 || which grib_dump
```

Record these 3 values to select in the GUI dropdowns on your Windows 11 PC:
1. **Target HPC OS / Arch:** e.g. `Linux x86_64 (HPC)`
2. **Target HPC Python Version:** e.g. `3.11` (use the `3.x` major.minor)
3. **Target HPC JAX / CUDA:** `jax[cuda12]` (if CUDA 12.x GPU) or `jax[cpu]` (if CPU-only)

---

## Stage 1 — Download on Institute PC (Windows 11, Internet-Connected)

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
   - Opens a GUI with dropdowns for **Target HPC OS/Arch**, **Target HPC Python Version** (`3.10`–`3.13`), **JAX/CUDA Target** (`jax[cuda12]` / `jax[cpu]`), and **GraphCast Model(s)** (`0` = **ALL**).
   - Cross-downloads Linux `manylinux` wheels right from Windows 11, skips existing files on reruns, and reports `[PASS] ALL SETUP DOWNLOADS COMPLETE`.

3. **Download ERA5 data for 1 year (Single + Pressure levels, monthly GRIBs):**
   - **Option A — Submit all 24 monthly requests for a year in parallel (fastest CDS queue):**
     ```bash
     python scripts/submit_cds_year.py
     ```
     Opens a GUI showing **Years Requested / On Disk** and a **Year** dropdown; fires all missing monthly single + pressure requests for that year at once (deduplicating against `era5_single_<YEAR>.grib` or any existing monthly GRIBs).
   - **Option B — Download one month at a time (if 200 GB disk space is tight):**
     ```bash
     python scripts/download_era5_yearly.py
     ```
     Opens a GUI loop with **Year** (`2017–2026`) and **Month** (`01..12` or `ALL`) dropdowns so you can move completed months to the 5 TB drive between downloads. Click **Done (0)** when finished.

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
- **`datasets/` (from CDS, 1-year study, monthly GRIBs)**:
  - `datasets/single_levels/<YEAR>/era5_single_<YEAR>_<MM>.grib` *(or `datasets/single_levels/era5_single_<YEAR>.grib` if full-year already downloaded)* — `10u`, `10v`, `2d`, `2t`, `msl`, `sst`, `sp`, `tp`, hourly
  - `datasets/pressure_levels/<YEAR>/era5_pressure_<YEAR>_<MM>.grib` — `z`, `q`, `t`, `u`, `v`, `w`, 13 levels `50..1000` hPa, hourly
