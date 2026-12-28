# Offline HPC Download & Transfer Specification (`AIWP_test`)

Repository: [https://github.com/AppleDinger/AIWP_test](https://github.com/AppleDinger/AIWP_test)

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
   ```cmd
   python scripts\download_setup_bundle.py
   ```
   - Opens a GUI with dropdowns for **Target HPC OS/Arch**, **Target HPC Python Version** (`3.10`–`3.13`), **JAX/CUDA Target** (`jax[cuda12]` / `jax[cpu]`), and **GraphCast Model(s)** (`0` = **ALL**).
   - Non-interactive / dry-run options: `--models 0 --target-os "Linux x86_64 (HPC)" --python-version 3.11 --jax-target jax[cuda12]`, `--force-wheels`, `--dry-run`.
   - Cross-downloads Linux `manylinux` wheels right from Windows 11, skips existing files on reruns, and reports `[PASS] ALL SETUP DOWNLOADS COMPLETE`.

3. **Download ERA5 data (6-hourly or complete all-GraphCast-models 10-year archive):**
   - **Option A — Submit missing monthly requests for 1 year or all 10 years (`2017-2026`) concurrently:**
     ```cmd
     python scripts\submit_cds_year.py
     python scripts\submit_cds_year.py --no-gui --year 2017 --workers 6
     python scripts\submit_cds_year.py --no-gui --year 2017 --dry-run
     ```
     For **all 10 years (`2017-2026`) at once** on HPC with **all GraphCast models** (`GraphCast` 37-level + `GraphCast_operational` + `GraphCast_small`) and no `~/.cdsapirc` on the HPC:
     ```bash
     python scripts/submit_cds_year.py --years 2017-2026 --all-models --no-gui --workers 6 --cds-key "<36-char-CDSAPI_KEY>"
     ```
     Opens a GUI showing **Years Requested / On Disk** and a **Year** dropdown; checks DNS connectivity, skips any month already on disk (or marked downloaded/transferred in `era5_tracking.json` unless `--ignore-tracking` / `--all-models` is used), and updates tracking safely across worker threads.
   - **Option B — Download one month at a time (for 200 GB disk -> 5 TB drive staging):**
     ```cmd
     python scripts\download_era5_yearly.py
     python scripts\download_era5_yearly.py --no-gui
     python scripts\download_era5_yearly.py --no-gui --dry-run
     ```
     Click **Done (0)** when finished.

4. **Track Downloaded & Transferred Months (kept outside `datasets/` in `era5_tracking.json`):**
   ```cmd
   python scripts\track_era5.py
   python scripts\track_era5.py --no-gui --year 2017
   python scripts\track_era5.py --sync
   python scripts\track_era5.py --year 2017 --month 02 --kind pressure --transferred
   ```
   *(Tracking lives in `era5_tracking.json` and `era5_requested_years.json` at the repo root—outside `datasets/`—so `datasets/` can be transferred as-is.)*

5. **Optional — Subsample any older hourly GRIBs to 6-hourly (`00/06/12/18` UTC) to save ~6× space:**
   ```cmd
   python scripts\hourly_to_six_hourly.py --in-place path\to\era5_pressure_2017_01.grib
   ```
   *(See [`run_model.md`](run_model.md) for `--keep-tp-hourly` and safe non-in-place options.)*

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
   pytest -q
   python scripts/run_graphcast_poc.py --year 2024 --month 01 --day1 01 --day2 02 --steps 4
   ```
4. **Run multi-day / multi-year Evaluation Study on HPC (Terminal-only / no GUI):**
   ```bash
   # Interactive terminal prompts (auto-detects headless HPC, or pass --no-gui):
   python scripts/run_eval_study.py --no-gui

   # Verify all required GRIB/model/stats files exist without running inference:
   python scripts/run_eval_study.py --range 010117-311217 --days 10 --model operational --check-only

   # Non-interactive Slurm / CLI command (supports --stride-days, --num-shards, --shard-id):
   python scripts/run_eval_study.py --range 010117-311217 --days 10 --model operational --batch-size 2
   ```
   - Auto-detects available GPUs (or runs Slurm array shards) and outputs CSV, JSON summary, static PNG, and offline interactive HTML (`outputs/eval_study_*_interactive.html`). See [`run_model.md`](run_model.md) for full model/evaluation options.

---

## Files Downloaded into `AIWP_test/`

- **`wheelhouse/*.whl`**: `requirements.txt` (`numpy`, `xarray`, `cfgrib`, `eccodes`, `netCDF4`, `matplotlib`, `cdsapi`, `pytest`) + `gcsfs`, `dm-haiku`, `jax[cuda12]`/`jax[cpu]`, `weathernext`, `gdm-xarray-jax`
- **`outputs/gc_cache/` (from `gs://dm_graphcast`)**:
  - Selected `.npz` model(s): `GraphCast_small` (1.0°, 13 levels), `GraphCast` (0.25°, 37 levels), `GraphCast_operational` (0.25°, 13 levels)
  - Stats & template: `diffs_stddev_by_level.nc`, `mean_by_level.nc`, `stddev_by_level.nc`, `source-era5_date-2022-01-01_res-1.0_levels-13_steps-01.nc`
- **`outputs/gc_cache/era5_2day/` (from CDS)**: `era5_single_2024_01_01_02.grib`, `era5_pressure_2024_01_01_02.grib`
- **`datasets/` (from CDS, 1-year study, monthly GRIBs)**:
  - `datasets/single_levels/<YEAR>/era5_single_<YEAR>_<MM>.grib` *(or `datasets/single_levels/era5_single_<YEAR>.grib` if full-year already downloaded)* — `10u`, `10v`, `2d`, `2t`, `msl`, `sst`, `sp`, `tp`, 6-hourly (`00:00`, `06:00`, `12:00`, `18:00` UTC; ~6× smaller, exact inputs for `GraphCast_operational`)
  - `datasets/pressure_levels/<YEAR>/era5_pressure_<YEAR>_<MM>.grib` — `z`, `q`, `t`, `u`, `v`, `w`, 13 levels `50..1000` hPa, 6-hourly (`00:00`, `06:00`, `12:00`, `18:00` UTC)
