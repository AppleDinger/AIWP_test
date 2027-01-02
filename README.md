# AIWP_test — Google Colab Global AI Weather Pipeline (`colab_run` branch)

Repository: [https://github.com/AppleDinger/AIWP_test](https://github.com/AppleDinger/AIWP_test)

Global-only evaluation pipeline for downloading ERA5 data, running **GraphCast (`gc_topmodel`)**, **FourCastNet (SFNO)**, and **Pangu-Weather** on **Google Colab** (operated from **Windows 11 + VS Code with the Google Colab extension**), and generating strictly gated 3-model comparisons and rolling animations.

> **Start here:** Read **[`COLAB_INSTRUCTIONS.md`](COLAB_INSTRUCTIONS.md)** and open **[`colab/AIWP_Colab_Runner.ipynb`](colab/AIWP_Colab_Runner.ipynb)** in VS Code with the **Google Colab** extension (`Google.colab`).
>
> *(HPC, Slurm, Windows-local, and air-gapped wheelhouse scripts are preserved on the `multi_system` and `HPC_ready` branches.)*

---

## Quick Start Inside Google Colab (Data First → Models Second)

Run inside Colab cells (prefix shell commands with `!`). See [`COLAB_INSTRUCTIONS.md`](COLAB_INSTRUCTIONS.md) for how `drive.mount` works in VS Code.

```bash
# --- PHASE 1: Free CPU Runtime (Download Datasets First, 0 GPU Units) ---
!git clone -b colab_run --single-branch https://github.com/AppleDinger/AIWP_test.git /content/AIWP_test
%cd /content/AIWP_test

# 1. Install lightweight dataset downloader (~5 sec, no ML deps yet) & set session CDS key
!python /content/AIWP_test/colab/setup_colab.py --profile datasets --drive-dir /content/AIWP_data
# (Set os.environ["CDSAPI_URL"] / os.environ["CDSAPI_KEY"] via getpass)

# 2A. Download & stream straight to ANY 5 TB Google Drive account via ya29 token (--sequential saves /content SSD):
!python /content/AIWP_test/common/transfer_to_drive.py --years 2017 --months 12 --profile all --datasets-dir /content/AIWP_data/datasets --workers 1 --upload-workers 1 --sequential --delete-after-upload --yes
# (Or 2B: if VS Code Colab is signed into your 5 TB Drive & mounted at /content/drive, use submit_cds_year.py --workers 1)

# --- PHASE 2: GPU Runtime (Mount 5 TB Drive / Shortcut, Setup ML, Run Inference) ---
# 3. Switch VS Code kernel to GPU (T4/L4/A100), mount Drive, clone repo, then setup ML & weights:
!python /content/AIWP_test/colab/setup_colab.py --profile all --drive-dir /content/drive/MyDrive/AIWP_data
!python /content/AIWP_test/colab/download_weights.py --profile all --variant operational --cache-root /content/drive/MyDrive/AIWP_data/outputs --non-interactive

# 4. Run one model at a time (e.g. GraphCast operational)
!python /content/AIWP_test/colab/run_model.py \
  --model graphcast --variant operational \
  --range 011217-211217 --init-hour 00 --days 10 --stride-days 10 \
  --datasets-dir /content/drive/MyDrive/AIWP_data/datasets \
  --cache-root /content/drive/MyDrive/AIWP_data/outputs \
  --out-dir /content/drive/MyDrive/AIWP_data/outputs \
  --non-interactive

# 5. Run gated 3-model comparison & animations (after running all 3 models)
!python /content/AIWP_test/common/compare_and_visualize.py \
  --models graphcast,fourcastnet,pangu \
  --range 011217-211217 --init-hour 00 --days 10 --stride-days 10 \
  --out-dir /content/drive/MyDrive/AIWP_data/outputs \
  --non-interactive
```

### Download on Desktop GUI / Windows PC & Stream Directly to Google Drive (Multi-Account Safe)
```powershell
# Interactive GUI mode (opens desktop Tkinter form with dropdowns + clickable token links):
python common/transfer_to_drive.py --gui

# CLI mode (or pass --delete-after-upload to remove local copies after verified Drive upload):
python common/transfer_to_drive.py

# Sync era5_tracking.json with datasets/ on disk (or pass --exact / --datasets-dir <path>):
python common/track_era5.py --sync
python common/track_era5.py --sync --exact --datasets-dir D:\era5_datasets
```
**Getting credentials (~1 min, zero disk caching):**
1. **CDS API Key (36-char UUID):** Sign in at `https://cds.climate.copernicus.eu/profile`, accept ERA5 **Terms of use** on any dataset Download tab once, and copy ONLY the UUID key (no `uid:` prefix).
2. **Google Drive Token (`ya29...`):** Open `https://developers.google.com/oauthplayground/` -> **Step 1**: expand `Drive API v3` -> check `https://www.googleapis.com/auth/drive` -> click **`Authorize APIs`** -> sign into destination Drive account -> **Step 2**: click **`Exchange authorization code for tokens`** -> copy **`Access token`** (`ya29...`). *(Click **`Refresh access token`** if >1h passes.)*

*(Colab Form dropdowns are built into [`colab/AIWP_Colab_Runner.ipynb`](colab/AIWP_Colab_Runner.ipynb), and `--gui` works on Desktop for `transfer_to_drive.py`, `submit_cds_year.py`, `download_weights.py`, `run_model.py`, `track_era5.py`, and `compare_and_visualize.py`.)*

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
