# AIWP_test — Google Colab Global AI Weather Pipeline (`colab_run` branch)

Repository: [https://github.com/AppleDinger/AIWP_test](https://github.com/AppleDinger/AIWP_test)

Global-only evaluation pipeline for downloading ERA5 data, running **GraphCast (`gc_topmodel`)**, **FourCastNet (SFNO)**, and **Pangu-Weather** on **Google Colab** (operated from **Windows 11 + VS Code with the Google Colab extension**), and generating strictly gated 3-model comparisons and rolling animations.

> **Start here:** Read **[`COLAB_INSTRUCTIONS.md`](COLAB_INSTRUCTIONS.md)** and open **[`colab/AIWP_Colab_Runner.ipynb`](colab/AIWP_Colab_Runner.ipynb)** in VS Code with the **Google Colab** extension (`Google.colab`).
>
> *(HPC, Slurm, Windows-local, and air-gapped wheelhouse scripts are preserved on the `multi_system` and `HPC_ready` branches.)*

---

## Quick Start Inside Google Colab

Run inside Colab cells (prefix shell commands with `!`):

```bash
# 1. Clone the colab_run branch in the Colab VM
!git clone -b colab_run --single-branch https://github.com/AppleDinger/AIWP_test.git /content/AIWP_test
%cd /content/AIWP_test

# 2. Install libeccodes, ffmpeg, and Python dependencies (keeps Colab CUDA jax/torch)
!python colab/setup_colab.py --profile all

# 3. Download ERA5 datasets (targeted month/year recommended for Colab disk)
!python common/submit_cds_year.py --years 2024 --months 01 --profile all --datasets-dir /content/AIWP_data/datasets --non-interactive

# 4. Download model weights & GraphCast stats
!python colab/download_weights.py --profile all --variant operational --cache-root /content/AIWP_data/outputs --non-interactive

# 5. Run one model at a time (e.g. GraphCast operational)
!python colab/run_model.py \
  --model graphcast --variant operational \
  --range 010124-210124 --init-hour 00 --days 10 --stride-days 10 \
  --datasets-dir /content/AIWP_data/datasets \
  --cache-root /content/AIWP_data/outputs \
  --out-dir /content/AIWP_data/outputs \
  --non-interactive

# 6. Run gated 3-model comparison & animations (after running all 3 models)
!python common/compare_and_visualize.py \
  --models graphcast,fourcastnet,pangu \
  --range 010124-210124 --init-hour 00 --days 10 --stride-days 10 \
  --out-dir /content/AIWP_data/outputs \
  --non-interactive
```

### Download on Windows PC & Stream Directly to Google Drive (Multi-Account Safe)
```powershell
python common/transfer_to_drive.py
# Or pass --delete-after-upload to remove local copies after verified Drive upload

# Sync era5_tracking.json with datasets/ on disk (or pass --exact / --datasets-dir <path>):
python common/track_era5.py --sync
python common/track_era5.py --sync --exact --datasets-dir D:\era5_datasets
```
Prompts per run for years, months, profile, CDS API key, and a Google Drive OAuth Access Token (`ya29...` from `https://developers.google.com/oauthplayground/` — no credentials are cached to disk so multiple accounts can be used freely).

---

## Directory Layout

- `colab/` — Google Colab runtime & notebook:
  - [`AIWP_Colab_Runner.ipynb`](colab/AIWP_Colab_Runner.ipynb) — End-to-end VS Code Colab extension notebook
  - [`setup_colab.py`](colab/setup_colab.py) — Installs `libeccodes0`, `ffmpeg`, and `requirements-colab.txt` + runs Colab pre-flight checks
  - [`download_weights.py`](colab/download_weights.py) — Downloads GraphCast checkpoints/stats, FourCastNet SFNO, Pangu ONNX, and optional 2-day demo
  - [`run_model.py`](colab/run_model.py) — Unified single-model runner (`graphcast`/`gc_topmodel`, `fourcastnet`, `pangu`) with CPU fallback
- `common/` — Shared pipeline core:
  - Independent dataset downloaders & Drive transfer (`submit_cds_year.py`, `transfer_to_drive.py`, `download_era5_yearly.py`, `download_common.py`, `track_era5.py`)
  - Prerequisite & version-skew checks (`env_checks.py`), GRIB normalizer (`grib_normalizer.py`), `era5_loader.py`, `hourly_to_six_hourly.py`
  - Standardized CSV/NetCDF/Zarr writers (`metrics_io.py`)
  - Gated comparison & animation script (`compare_and_visualize.py`) and model adapters (`backends/`)
- `docs/` — Reference guides:
  - **[`COLAB_INSTRUCTIONS.md`](COLAB_INSTRUCTIONS.md)** — Complete Windows 11 + VS Code Colab extension setup & operations guide
  - [`docs/MODEL_RUNNER_GUIDE.md`](docs/MODEL_RUNNER_GUIDE.md) — CLI flags and prompts for `colab/run_model.py`
  - [`docs/OUTPUT_AND_CSV_SCHEMA.md`](docs/OUTPUT_AND_CSV_SCHEMA.md) — Canonical CSV, NetCDF/Zarr, and manifest schema
  - [`docs/PANGU_HANDOFF_GUIDE.md`](docs/PANGU_HANDOFF_GUIDE.md) — External Pangu-Weather NetCDF import workflow
  - [`docs/COMPARISON_AND_VISUALS.md`](docs/COMPARISON_AND_VISUALS.md) — Strict multi-model gating and animation options
- `tests/` — Offline unit tests (`python -m pytest -v`)
