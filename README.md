# AIWP_test — Multi-System Global AI Weather Pipeline (`multi_system` branch)

Repository: [https://github.com/AppleDinger/AIWP_test](https://github.com/AppleDinger/AIWP_test)

Headless, global-only pipeline for downloading ERA5 data (`2017–2026`), running **GraphCast (`gc_topmodel`)**, **FourCastNet**, and **Pangu-Weather** on **Linux HPC**, inspecting/plotting locally on **Windows 11**, and generating strictly gated 3-model comparisons and rolling animations.

---

## Step 0 (First Thing After `git clone`): Download Global Datasets First

The dataset downloaders have **zero heavy ML/GRIB dependencies** (`requirements-datasets.txt` installs only `cdsapi`). Run them immediately after cloning before setting up any model stack:

### Windows 11 PowerShell
```powershell
.\windows_local\download_datasets.ps1
# Or manually:
# python -m pip install -r requirements-datasets.txt
# python common/submit_cds_year.py
```

### Linux / HPC Bash
```bash
pip install -r requirements-datasets.txt
python common/submit_cds_year.py --years all --months all --profile all --workers 6
```

---

## Directory Layout

- `common/` — Shared, runtime-agnostic modules:
  - Independent dataset downloaders (`submit_cds_year.py`, `download_era5_yearly.py`, `download_common.py`, `track_era5.py`)
  - Prerequisite & version-skew checks (`env_checks.py`), GRIB normalizer (`grib_normalizer.py`), `era5_loader.py`
  - Standardized CSV/NetCDF/Zarr writers (`metrics_io.py` with Windows Excel `PermissionError` fallback)
  - Gated comparison & animation script (`compare_and_visualize.py`) and model adapters (`backends/`)
- `linux_hpc/` — Linux HPC runtime:
  - Read-only node probe (`hpc_probe.sh`), offline bundle/wheelhouse builder (`download_setup_bundle.py`), offline installer (`setup_hpc_offline.sh`)
  - Unified headless single-model runner (`run_model.py`, with automatic GPU-to-CPU fallback) and Slurm template (`run_model.slurm`)
- `hpc_offline/` — Windows-to-air-gapped-HPC packager:
  - Run `.\hpc_offline\build_hpc_bundle.ps1` on an internet-connected Windows PC to download `python_portable.tar.gz`, Linux `wheelhouse/*.whl`, and all model weights (`gc_cache/`, `fcn_cache/`, `pangu_cache/`) without installing CUDA12 wheels into Windows `.venv`
  - Pre-transfer verification (`verify_offline_bundle.py`) and air-gapped HPC installer (`install_on_hpc.sh`)
- `windows_local/` — Windows 11 local runtime (guarded against full global CUDA12 builds on 8 GB VRAM / 16 GB RAM):
  - `download_datasets.ps1`, `setup_windows.ps1`, `check_local_env.py`, `inspect_grib.py`, `sanity_plot.py`, `run_compare.py`
- `docs/` — Setup, compatibility matrix, schema, and troubleshooting guides:
  - **[`docs/SETUP_MULTI_SYSTEM.md`](docs/SETUP_MULTI_SYSTEM.md)** — Complete copy-paste Windows + Linux/HPC setup, version matrix, and troubleshooting runbook.
  - [`docs/MODEL_RUNNER_GUIDE.md`](docs/MODEL_RUNNER_GUIDE.md) — CLI flags and prompts for `linux_hpc/run_model.py`.
  - [`docs/OUTPUT_AND_CSV_SCHEMA.md`](docs/OUTPUT_AND_CSV_SCHEMA.md) — Canonical CSV, NetCDF/Zarr, and manifest schema.
  - [`docs/PANGU_HANDOFF_GUIDE.md`](docs/PANGU_HANDOFF_GUIDE.md) — External Pangu-Weather NetCDF import workflow.
  - [`docs/COMPARISON_AND_VISUALS.md`](docs/COMPARISON_AND_VISUALS.md) — Strict multi-model gating and animation options.
