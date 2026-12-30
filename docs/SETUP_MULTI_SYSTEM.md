# Multi-System Setup & Operations Guide (`AIWP_test` — `multi_system` Branch)

This guide gives **exact, copy-paste terminal commands** for running `AIWP_test` across two explicit runtimes:
1. **Windows 11 Local (`windows_local/`)** — dataset downloads, GRIB inspection, CSV checks, subset sanity plots, and post-processing/gated comparison (guarded for 8 GB VRAM / 16 GB RAM).
2. **Linux HPC (`linux_hpc/`)** — read-only node probe, offline Python 3.11 + CUDA wheelhouse builder, Slurm/headless global `0.25°` model inference (`graphcast` / `gc_topmodel`, `fourcastnet`, `pangu`).
3. **Shared Core (`common/`)** — independent CDS ERA5 downloaders, GRIB normalizer, canonical CSV/NetCDF/Zarr writers, and gated comparison/animation engine.

> **Global Prediction Only:** All model runs use **global** `0.25°` (or `1.0°` for `GraphCast_small`) ERA5 inputs and produce global forecasts. No India-only GRIB clipping is required.

---

## 0. FIRST STEP AFTER `git clone` — Download Global Datasets Independently

The dataset download scripts are **100% independent** of `jax`, `torch`, `earth2studio`, `eccodes`, `cfgrib`, and GPU drivers. Run them **first** immediately after cloning the repo.

### Windows 11 PowerShell (Run & Sit Back — Global 2017–2026 Superset)
```powershell
git clone https://github.com/AppleDinger/AIWP_test.git
cd AIWP_test
git checkout multi_system

# Option A: One-command wrapper (creates lightweight .venv, installs only cdsapi, downloads 2017-2026 global all-model superset)
.\windows_local\download_datasets.ps1

# Option B: Manual step-by-step
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
# Verify your prompt now starts with (.venv)
python -m pip install -r requirements-datasets.txt
python common/submit_cds_year.py
```

### Linux / HPC Bash (Run & Sit Back with `tmux` + Log Redirection)
```bash
git clone https://github.com/AppleDinger/AIWP_test.git
cd AIWP_test
git checkout multi_system

python3 -m venv .venv
source .venv/bin/activate
# Verify (.venv) is active:
which python

pip install -r requirements-datasets.txt

# Start a persistent tmux session so SSH disconnects never stop your download
tmux new -s era5_dl
mkdir -p logs
python common/submit_cds_year.py --years all --months all --profile all --workers 6 2>&1 | tee logs/cds_download.log
# Detach anytime with: Ctrl+B then D   |   Re-attach later with: tmux attach -t era5_dl
```

**What `common/submit_cds_year.py` does automatically:**
- **Two-Phase Batch Queueing:** **Phase 1** submits **all** pending CDS requests up front (`wait_until_complete=False`) and saves job `request_id`s in `era5_pending_jobs.json`, so CDS processes all months server-side in parallel rather than waiting one-by-one. **Phase 2** runs concurrent download workers (default `--workers 6`) to stream completed files as they finish—and re-attaches to saved `request_id`s on resume without creating duplicate CDS jobs.
- **Transfer-Aware Tracking Confirmation:** Checks `era5_tracking.json` for files marked `downloaded` or `transferred` that are missing from `datasets/`. In interactive mode, **prompts you to confirm** whether to skip them (already safely moved to external drive/HPC) or answer `n` to re-download if datasets were lost. After moving `datasets/`, mark them transferred with:
  ```bash
  python common/track_era5.py --mark-all-transferred
  ```
- **Years:** `all` (`2017-2026`), or e.g. `2024` / `2020-2024`.
- **Months:** `all` (`01-12`), or e.g. `01-03`.
- **Profile:** `all` (global `0.25°` superset covering GraphCast 37L, FourCastNet `u100`/`v100`/`tcwv`/`r`, Pangu, 24h `tp`, and static `era5_static_025.grib`).
- **CDS API key:** Reads `CDSAPI_KEY` from `--cds-key`, env var, `~/.cdsapirc`, or `.env` (or prompts securely and saves `~/.cdsapirc`).

> **CDS Lag Note:** Copernicus CDS ERA5 has a **3–5 day processing lag** behind real time. Requests touching the current month/week will skip days not yet published on CDS.

---

## 1. Version-Compatibility Matrix

| Component | Windows 11 Local (`windows_local/`) | Linux HPC GPU (`linux_hpc/`) | Notes & Automated Guard |
| :--- | :--- | :--- | :--- |
| **Python (Datasets only)** | 3.8 – 3.13+ | 3.8 – 3.13+ | `requirements-datasets.txt` only needs `cdsapi>=0.7.0`. |
| **Python (Analysis / Plotting)** | **3.10 – 3.12** (3.13 works for GRIB/CSV only) | **3.10 – 3.12** (**3.11** recommended) | `common/env_checks.py` **flags Python 3.13 / 3.14+** as incompatible with `jax[cuda12]` / `graphcast` / `weathernext` wheels. |
| **CUDA (`jax` wheels)** | **None** (`requirements-windows.txt` excludes CUDA12) | **`cuda12` or `cuda13`** (probed via `hpc_probe.sh`) | Never guess `cuda12` vs `cuda13` on Windows; probe the target Linux node first. |
| **`xarray` / `weathernext`** | `xarray<=2026.2.0` | `xarray<=2026.2.0` | Guarded automatically in `common/env_checks.py` and pinned in requirements. |
| **GRIB / NetCDF / Zarr** | `eccodes`, `cfgrib`, `netCDF4`, `h5netcdf`, `zarr` | `eccodes`, `cfgrib`, `netCDF4`, `h5netcdf`, `zarr` | Checked by `common/env_checks.py`. |
| **Animations (`ffmpeg`)** | Optional (`ffmpeg` -> `.mp4`, else Pillow `.gif`) | Optional (`ffmpeg` -> `.mp4`, else Pillow `.gif`) | `compare_and_visualize.py` automatically falls back to `.gif` if `ffmpeg` is missing. |

### GRIB & API Schema Rules Handled Automatically
- **`valid_time` (coord) vs `time` (dim):** `cfgrib.open_datasets` splits mixed instantaneous (`t2m`, `u100`, `v100`) and accumulated (`tp`) fields into multiple hypercubes; `common/grib_normalizer.py` merges them cleanly along `valid_time` → `time`.
- **`Dataset.sizes` vs `Dataset.dims`:** All code uses `ds.sizes[...]` (avoiding deprecated `.dims` dictionary indexing).
- **Coordinates & Units:** Latitude is normalized ascending (`-90..90`), longitude `0..360`, pressure levels ascending (`50..1000` hPa, 13L or 37L), and arrays cast to `float32` (with optional `bf16` casting inside GraphCast forward pass).

---

## 2. Windows 11 Local Setup & Commands (8 GB VRAM / 16 GB RAM Safe)

> **Hardware Guard:** Windows local machines with **8 GB VRAM** (e.g., RTX 4060) and **16 GB RAM** cannot run full global `0.25°` GraphCast/CUDA12 inference or build Linux CUDA12 wheelhouses without OOM. `windows_local/` enforces this guard automatically.

### Setup `.venv` on Windows 11
```powershell
cd C:\path\to\AIWP_test
.\windows_local\setup_windows.ps1
.\.venv\Scripts\Activate.ps1
```
Verify `(.venv)` appears in your prompt and run the environment check:
```powershell
python windows_local/check_local_env.py
```

### Inspect Downloaded GRIBs & Run Subset Sanity Plots
```powershell
# Inspect a single + pressure GRIB pair (checks t2m, u100, v100, valid_time, 13L/37L, 6h tp)
python windows_local/inspect_grib.py `
  --single outputs/gc_cache/era5_2day/era5_single_2024_01_01_02.grib `
  --pressure outputs/gc_cache/era5_2day/era5_pressure_2024_01_01_02.grib `
  --include-optional

# Validate a model's metrics.csv and generate lightweight sanity PNG plots
python windows_local/sanity_plot.py `
  --csv outputs/graphcast/010124_310124_operational_h00_d10_s10/metrics.csv `
  --nc outputs/graphcast/010124_310124_operational_h00_d10_s10/forecast.nc
```

### Run Gated 3-Model Comparison & Animations Locally (After Copying `outputs/` from HPC)
```powershell
python windows_local/run_compare.py `
  --models graphcast,fourcastnet,pangu `
  --range 010124-310124 --init-hour 00 --days 10 --stride-days 10 `
  --anim-vars temp_2m_C,geopotential_500hPa_m2s2 --anim-mode rollout `
  --non-interactive
```

---

## 3. Linux HPC Setup & Headless Execution (`linux_hpc/`)

### Step 3A — Probe Target HPC Node First (Read-Only)
```bash
cd /path/to/AIWP_test
bash linux_hpc/hpc_probe.sh --save logs/hpc_probe_report.txt
```
Check the probe output for:
- `Recommended JAX CUDA extra: cuda12` (or `cuda13`)
- Available Python `3.10–3.12` (or whether bundled portable Python `3.11` is needed)

### Step 3B — Build Offline Bundle (Windows Internet PC via `hpc_offline/`, or Linux Login Node)

#### Option 1: From an Internet-Connected Windows 11 PC (`hpc_offline/`)
Use `hpc_offline/` to cross-download `python_portable.tar.gz`, Linux `wheelhouse/*.whl`, and all model weights (`gc_cache/`, `fcn_cache/`, `pangu_cache/`) for an air-gapped HPC **without touching your Windows `.venv`**:

```powershell
# Guided interactive mode (prompts for probed cuda12 vs cuda13, profile, and isolated Earth2Studio prefetch)
.\hpc_offline\build_hpc_bundle.ps1

# Or non-interactive one-liner (after confirming cuda12 via hpc_probe.sh):
.\hpc_offline\build_hpc_bundle.ps1 -Cuda cuda12 -PythonVersion 3.11 -Profile all -PrefetchE2S -NonInteractive

# Verify everything is ready before copying to USB / scp / rsync:
python hpc_offline/verify_offline_bundle.py
```

#### Option 2: Directly on an Internet-Connected Linux Login Node (`linux_hpc/`)
```bash
# Uses probed CUDA (auto-detected on Linux, or pass --cuda cuda12 / --cuda cuda13)
python linux_hpc/download_setup_bundle.py \
  --profile all \
  --target-os linux_x86_64 \
  --python-version 3.11 \
  --cuda auto \
  --models 0 \
  --non-interactive
```

### Step 3C — Install Offline on Air-Gapped HPC Node
After transferring the repo + `wheelhouse/` + `python_portable.tar.gz` + `outputs/` + `datasets/` to the HPC:
```bash
bash hpc_offline/install_on_hpc.sh
source .venv/bin/activate
# Verify (.venv) is active:
python -m common.env_checks --mode linux_gpu_run
```

### Step 3D — Run One Model at a Time (Headless `tmux` or Slurm; CPU Fallback Built-In)

All 3 models support **automatic CPU fallback** with `--device auto` (or explicit `--device cpu` when no GPU is available):
- **GraphCast:** sets `JAX_PLATFORMS=cpu` (tip: add `--precision fp32` when running on CPU).
- **FourCastNet:** runs `torch.device("cpu")` and automatically disables `fp16` casting.
- **Pangu-Weather:** falls back to ONNX `CPUExecutionProvider`.

#### Interactive / `tmux` ("Run and Sit Back" Defaults)
```bash
tmux new -s aiwp_run
source .venv/bin/activate
mkdir -p logs

# 1. GraphCast / gc_topmodel (0.25 deg 13L operational, bf16, batch=1, seed=0)
python linux_hpc/run_model.py \
  --model graphcast --variant operational \
  --range 010124-310124 --init-hour 00 --days 10 --stride-days 10 \
  --batch-size 1 --precision bf16 --device auto --seed 0 \
  --non-interactive 2>&1 | tee logs/graphcast_run.log

# 2. FourCastNet / SFNO (0.25 deg 13L, fp16)
python linux_hpc/run_model.py \
  --model fourcastnet --variant fcnv2_sm \
  --range 010124-310124 --init-hour 00 --days 10 --stride-days 10 \
  --precision fp16 --device auto --seed 0 \
  --non-interactive 2>&1 | tee logs/fourcastnet_run.log

# 3. Pangu-Weather (0.25 deg 13L ONNX cascade, fp32)
python linux_hpc/run_model.py \
  --model pangu --variant pangu24_6 \
  --range 010124-310124 --init-hour 00 --days 10 --stride-days 10 \
  --precision fp32 --device auto --seed 0 \
  --non-interactive 2>&1 | tee logs/pangu_run.log
```
*(Or edit and submit `sbatch linux_hpc/run_model.slurm`.)*

### Step 3E — Run Gated 3-Model Comparison & Rolling Animations
```bash
python common/compare_and_visualize.py \
  --models graphcast,fourcastnet,pangu \
  --range 010124-310124 --init-hour 00 --days 10 --stride-days 10 \
  --anim-vars temp_2m_C,geopotential_500hPa_m2s2 --anim-mode rollout \
  --non-interactive 2>&1 | tee logs/compare.log
```

---

## 4. Plain-English Flag & Output Path Reference

### Key Flags (`linux_hpc/run_model.py`)
- `--model`: Which single model to run (`graphcast`, `gc_topmodel` alias, `fourcastnet`, `pangu`).
- `--variant`: Checkpoint version (`operational` 0.25° 13L, `graphcast` 0.25° 37L, `small` 1.0° 13L; `fcnv2_sm`/`fcn`; `pangu24_6`/`pangu24`/`pangu6`).
- `--range`: Inclusive evaluation window in `ddmmyy-ddmmyy` (e.g. `010124-310124`).
- `--days`: Forecast lead length in days (`10` = 40 steps of 6 hours).
- `--stride-days`: Days between forecast start dates (default equals `--days`).
- `--precision`: `bf16` (default for GraphCast), `fp16` (FourCastNet), `fp32` (Pangu ONNX).
- `--zarr`: Also writes `forecast.zarr` next to `forecast.nc`.
- `--check-only`: Checks environment, weights, and ERA5 GRIBs without running inference.

### Output Paths
- Single-model outputs: `outputs/<model>/<range>_<variant>_h<cycle>_d<days>_s<stride>/`
  - `metrics.csv`, `summary.json`, `forecast.nc` (plus `forecast.zarr` if `--zarr`), `manifest.json`, `plots/`
- Comparison outputs: `outputs/comparison/<range>_h<cycle>_d<days>_s<stride>/`
  - `comparison_metrics.csv`, `comparison_metrics_wide.csv`, `comparison_summary.json`, `comparison_manifest.json`, `scorecard.png`, `lead_rmse_mae_bias.png`, `spatial_*.png`, `comparison_interactive.html`, `anim_*.mp4` (or `.gif`)

---

## 5. Known Issues & Fixes (Troubleshooting Runbook)

1. **ONNX / XLA GPU Memory Ballooning (OOM on 2nd/3rd rollout step)**
   - **Cause:** JAX/XLA preallocates ~75–90% of GPU VRAM on startup; ONNX Runtime's CPU memory arena retains step buffers across rollout steps.
   - **Fix (Built-in):** `linux_hpc/run_model.py` and `graphcast_backend.py` set `XLA_PYTHON_CLIENT_PREALLOCATE=false`, and `pangu_backend.py` disables `enable_cpu_mem_arena`, `enable_mem_pattern`, and `enable_mem_reuse`. Keep `--batch-size 1` on 16–24 GB GPUs.

2. **Windows Excel `PermissionError` When Writing CSVs**
   - **Cause:** Opening `metrics.csv` or `comparison_metrics.csv` in Excel locks the file on Windows.
   - **Fix (Built-in):** `write_csv_with_fallback()` in `common/metrics_io.py` catches `PermissionError` and automatically writes a timestamped file (`metrics_YYYYMMDD_HHMMSS.csv`) while logging the exact path in `manifest.json`.

3. **CDS ERA5 Processing Lag (3–5 Days)**
   - **Cause:** ERA5 reanalysis is published ~3–5 days behind the current UTC date.
   - **Fix:** Avoid requesting dates within the last 5 days of today; if a current-month download fails on the newest days, re-run `common/submit_cds_year.py` a few days later (existing `.grib` files are automatically skipped).

4. **RTX 4060 (8 GB VRAM) / 16 GB RAM Boundaries on Windows**
   - **Cause:** Global `0.25°` 13L/37L GraphCast and `jax[cuda12]` wheelhouses exceed 8 GB VRAM / 16 GB RAM.
   - **Fix:** Run dataset downloads (`common/submit_cds_year.py`), GRIB inspection (`windows_local/inspect_grib.py`), sanity plots (`windows_local/sanity_plot.py`), and gated comparison (`windows_local/run_compare.py`) on Windows; run full global inference on `linux_hpc/`.

5. **Python 3.13 / 3.14 Wheel Errors (`jax[cuda12]` / `graphcast` / `weathernext`)**
   - **Cause:** Prebuilt GPU wheels and DeepMind dependencies target Python `3.10–3.12`.
   - **Fix:** Run `bash linux_hpc/hpc_probe.sh` and use Python `3.11` (`python_portable.tar.gz` via `linux_hpc/download_setup_bundle.py`).
