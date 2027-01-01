# Google Colab Instructions (`AIWP_test` — `colab_run` Branch)

**Target Setup:** Windows 11 PC + VS Code + official **Google Colab** extension (`Google.colab`), running global AI weather evaluation on Google Colab cloud GPUs.

> **Branch note:** This `colab_run` branch removes HPC/Slurm/air-gapped wheelhouse (`wheelhouse/`, `hpc_offline/`, `linux_hpc/`, `windows_local/`) files so the repo stays clean for Google Colab. Those setups remain preserved on the `multi_system` and `HPC_ready` branches.

---

## 1. How VS Code + Google Colab Extension Works on Windows

Before running commands, keep this mental model clear:

1. **Where your notebook runs:**
   - You open `colab/AIWP_Colab_Runner.ipynb` in **VS Code on Windows 11**.
   - When you attach the **Colab** kernel (`Select Kernel` → `Colab`), every code cell executes on **Google's remote Linux Ubuntu GPU VM** (`/content`), **not** on your Windows PC.
2. **Where VS Code's Terminal runs:**
   - VS Code's bottom Terminal panel runs **Windows PowerShell** on your local machine—**not** on Colab!
   - To run shell commands on the Colab cloud VM, put `!` in front of commands inside a notebook cell (e.g., `!nvidia-smi`, `!python colab/run_model.py ...`).
3. **Why `google.colab.userdata` does NOT work in VS Code:**
   - Google Colab's Secrets sidebar (`userdata.get(...)`) relies on the Colab web browser bridge and times out under the VS Code Colab extension.
   - Instead, set `os.environ["CDSAPI_KEY"]` via `getpass.getpass()` or pass `--cds-key` per session (credentials are intentionally never cached to disk so you can switch across multiple CDS and Google Drive accounts freely).
4. **Syncing local code edits to Colab:**
   - Because the Colab VM clones from GitHub (`colab_run` branch), push any local edits you make in VS Code on Windows (`git push origin colab_run`) and pull them in Step 2 of the notebook.

---

## 2. One-Time Windows 11 VS Code Setup

1. Install **VS Code** on Windows 11.
2. Open Extensions (`Ctrl+Shift+X`) and install:
   - **Google Colab** (Publisher: `Google`, ID: `Google.colab`)
   - **Jupyter** (Publisher: `Microsoft`, installed automatically with Colab)
3. Open your cloned repo on the `colab_run` branch:
   ```powershell
   git clone -b colab_run https://github.com/AppleDinger/AIWP_test.git
   cd AIWP_test
   code .
   ```
4. Open [`colab/AIWP_Colab_Runner.ipynb`](colab/AIWP_Colab_Runner.ipynb) in VS Code.
5. Click **Select Kernel** (top-right of the notebook) → **Colab** → **New Colab Server**:
   - Sign in with your Google account in the browser prompt.
   - Choose **GPU** → **T4** (Free tier) or **L4** / **A100** (Colab Pro/Pro+).

---

## 3. Colab Hardware & Storage Planning

### GPU Tier Compatibility

| Colab GPU | VRAM | System RAM (typical) | Recommended Models & Settings |
| :--- | :--- | :--- | :--- |
| **T4 (Free)** | 16 GB | ~12.7 GB | `graphcast` (`small` 1.0°), `fourcastnet` (`fcnv2_sm`, `fp16`), `pangu` (`pangu24_6`, `fp32`). `graphcast` (`operational` 0.25° 13L) is tight—use `--batch-size 1` and keep other apps closed; switch to `--variant small` or L4/A100 if OOM occurs. |
| **L4 (Pro)** | 24 GB | ~53 GB | `graphcast` (`operational` 0.25° 13L, `bf16`), `fourcastnet` (`fcnv2_sm`), `pangu` (`pangu24_6`). |
| **A100 (Pro+)** | 40 / 80 GB | ~83 GB | All models including full 37-level `graphcast` (`--variant graphcast`, `0.25°`, 37L). |
| **CPU Fallback** | — | ~12.7 GB | Automatic via `--device auto` (or `--device cpu`). Best with `graphcast --variant small --precision fp32` for smoke runs. |

### Ephemeral `/content` Disk vs. Google Drive (Including Colab Pro + Large Drive)

- **Ephemeral `/content` VM disk (~78–112 GB free on standard VMs):** Fast local SSD, resets when the Colab runtime disconnects/times out.
- **Google Drive (`/content/drive/MyDrive/AIWP_data`):** Survives Colab disconnects and syncs automatically to Windows if you run **Google Drive for Desktop**.
  - **Free 15 GB Drive:** Only store model outputs (`outputs/comparison`, `metrics.csv`, `plots/`) and small caches in Drive; download GRIBs to `/content/AIWP_data` and clean up per month.
  - **Large Drive (e.g. 5 TB, ~80 GB/month 37-level GRIBs) on Colab Pro:**
    - Read `--datasets-dir` directly from Google Drive (`/content/drive/MyDrive/...`) unless `df -h /content` shows `>130 GB` free.
    - Toggle **High-RAM** when launching your **L4** / **A100** runtime (~53–83 GB RAM) so `cfgrib` GRIB header indexing + `xarray` + model weights stay well under RAM limits.
    - **Save Compute Units:** Never leave an L4/A100 runtime open waiting on CDS downloads or weight caching—use `common/transfer_to_drive.py` on Windows or a **Free CPU** Colab runtime for downloads and `colab/download_weights.py`, and disconnect the GPU runtime as soon as inference finishes.
    - **Cross-month `--days` check:** `--range 010124-210124 --days 10 --stride-days 10` verifies completely within month `01`, whereas `010124-310124 --days 10` also needs month `02` for truth on the Jan 31 init date.

---

## 4. Step-by-Step Colab Execution Guide

You can simply run cells 1–10 in [`colab/AIWP_Colab_Runner.ipynb`](colab/AIWP_Colab_Runner.ipynb), or execute these exact commands inside notebook cells (`!command`):

### Step A — Mount Drive (Optional) & Clone `colab_run`
```python
from google.colab import drive
drive.mount('/content/drive')  # Optional: omit if using ephemeral /content
```
```bash
!git clone -b colab_run --single-branch https://github.com/AppleDinger/AIWP_test.git /content/AIWP_test
%cd /content/AIWP_test
```

### Step B — Install Colab Dependencies
`colab/setup_colab.py` installs `libeccodes0`, `libeccodes-tools`, `ffmpeg`, and `requirements-colab.txt` **without** overwriting Colab's pre-installed CUDA-matched `jax` and `torch`:
```bash
!python colab/setup_colab.py --profile all
```
*(Use `--profile graphcast`, `--profile fourcastnet`, `--profile pangu`, or `--profile datasets` for faster single-model installs.)*

### Step C — Configure Copernicus CDS API Key (Per-Session, Multi-Account Safe)
Get your 36-character UUID API key from [https://cds.climate.copernicus.eu/profile](https://cds.climate.copernicus.eu/profile), then run in a cell (or omit and let `submit_cds_year.py` / `transfer_to_drive.py` prompt you per run):
```python
import getpass, os

key = getpass.getpass("CDS API key: ").strip()
os.environ["CDSAPI_URL"] = "https://cds.climate.copernicus.eu/api"
os.environ["CDSAPI_KEY"] = key
```
*(Keys are kept strictly in memory for the current session—nothing is written to `~/.cdsapirc` or Google Drive, so you can re-run or switch CDS accounts anytime.)*

### Step D — Download ERA5 Datasets (Targeted Months Recommended on Colab)
```bash
# Example: January 2024 global ERA5 superset (recommended start on Colab)
!python common/submit_cds_year.py \
  --years 2024 --months 01 --profile all \
  --datasets-dir /content/AIWP_data/datasets \
  --workers 6 --non-interactive
```
- Uses **two-phase batch queueing** (submits all pending requests up front, then downloads in parallel and saves job IDs in `era5_pending_jobs.json` for safe resume).
- **Stream Downloads Directly to Google Drive (Recommended on Windows PC with Multi-TB Drive):**
  To download ERA5 months on your Windows PC and immediately upload each completed `.grib` file to Google Drive as soon as it finishes:
  ```powershell
  python common/transfer_to_drive.py
  # Optional: remove local copy after verified upload to save local SSD space
  # python common/transfer_to_drive.py --delete-after-upload
  ```
  - Prompts per run for **years**, **months**, **profile**, **CDS API key**, and **Google Drive OAuth Access Token (`ya29...`)** from `https://developers.google.com/oauthplayground/` (`Drive API v3` → `https://www.googleapis.com/auth/drive`).
  - Neither CDS API keys nor Google Drive tokens are cached to disk, so you can freely switch across multiple CDS and Google Drive accounts on every run (and if a token expires mid-upload after 60 min, the script prompts for a fresh token and resumes at the exact byte offset).
  - Automatically skips files already on Google Drive with matching byte size, resumes interrupted chunked uploads, and marks completed files `transferred=True` in `era5_tracking.json`.
  - To sync `era5_tracking.json` with your `datasets/` folder (or a custom folder on another drive) anytime:
    ```powershell
    # Standard sync: marks files on disk downloaded=True and clears stale untransferred entries (keeps transferred=True):
    python common/track_era5.py --sync
    # Exact sync: strictly rebuilds both downloaded and transferred flags from disk only:
    python common/track_era5.py --sync --exact
    # Custom folder/drive:
    python common/track_era5.py --sync --exact --datasets-dir D:\era5_datasets
    ```
- To shrink hourly GRIBs ~6x on disk (while keeping hourly precipitation `tp`):
  ```bash
  !python common/hourly_to_six_hourly.py --dir /content/AIWP_data/datasets --in-place --keep-tp-hourly
  ```
- For a tiny **2-day 1.0° quick test** with `GraphCast_small`, skip full CDS monthly files and pass `--with-demo` in Step E.

### Step E — Download Model Weights & Stats
```bash
# Download all weights (or pass --variant operational / small / graphcast to save space)
!python colab/download_weights.py \
  --profile all --variant operational \
  --cache-root /content/AIWP_data/outputs \
  --non-interactive
```
*(Add `--with-demo` if you also want the 2-day 1.0° ERA5 demo GRIBs in `outputs/gc_cache/era5_2day/`.)*

### Step F — Run One Model at a Time
Run each model via `!python colab/run_model.py ...` so GPU VRAM is completely freed between models, and pass the **entire evaluation `--range`** in one invocation per model so `cfgrib` only scans each monthly GRIB once (especially important when reading 80 GB GRIBs directly from Google Drive):

```bash
# 1. GraphCast / gc_topmodel (0.25 deg 13L operational, bf16)
!python colab/run_model.py \
  --model graphcast --variant operational \
  --range 010124-210124 --init-hour 00 --days 10 --stride-days 10 \
  --batch-size 1 --precision bf16 --device auto --seed 0 \
  --datasets-dir /content/AIWP_data/datasets \
  --cache-root /content/AIWP_data/outputs \
  --out-dir /content/AIWP_data/outputs \
  --non-interactive

# 2. FourCastNet / SFNO (0.25 deg 13L, fp16)
!python colab/run_model.py \
  --model fourcastnet --variant fcnv2_sm \
  --range 010124-210124 --init-hour 00 --days 10 --stride-days 10 \
  --precision fp16 --device auto --seed 0 \
  --datasets-dir /content/AIWP_data/datasets \
  --cache-root /content/AIWP_data/outputs \
  --out-dir /content/AIWP_data/outputs \
  --non-interactive

# 3. Pangu-Weather (0.25 deg 13L ONNX cascade, fp32)
!python colab/run_model.py \
  --model pangu --variant pangu24_6 \
  --range 010124-210124 --init-hour 00 --days 10 --stride-days 10 \
  --precision fp32 --device auto --seed 0 \
  --datasets-dir /content/AIWP_data/datasets \
  --cache-root /content/AIWP_data/outputs \
  --out-dir /content/AIWP_data/outputs \
  --non-interactive
```
*(Quick low-VRAM T4 test: use `--model graphcast --variant small`.)*

### Step G — Run Gated 3-Model Comparison & Rolling Animations
```bash
!python common/compare_and_visualize.py \
  --models graphcast,fourcastnet,pangu \
  --range 010124-210124 --init-hour 00 --days 10 --stride-days 10 \
  --anim-vars temp_2m_C,geopotential_500hPa_m2s2 --anim-mode rollout \
  --out-dir /content/AIWP_data/outputs \
  --non-interactive
```
- Refuses to run if any model is missing or has mismatched `(init_time, lead_hours)`, and prints the maximum overlapping window.
- Produces `comparison_metrics.csv`, `comparison_metrics_wide.csv`, `comparison_summary.json`, `scorecard.png`, `lead_rmse_mae_bias.png`, `spatial_*.png`, `comparison_interactive.html`, and `anim_*.mp4` (or `.gif`).

### Step H — Inspect Results & Move Outputs to Windows
- View PNGs directly inline inside VS Code using `IPython.display.Image(...)` (Step 9 of the notebook).
- Copy finished outputs (excluding weight caches) to Google Drive (syncs to Windows via Google Drive for Desktop), or zip and download:
  ```bash
  !cd /content/AIWP_data/outputs && zip -r /content/aiwp_results.zip graphcast fourcastnet pangu comparison
  ```

---

## 5. Troubleshooting (Colab + VS Code Extension)

1. **`userdata.get()` hangs / times out in VS Code**
   - **Cause:** `google.colab.userdata` requires the browser Colab UI bridge, which is absent in VS Code.
   - **Fix:** Use `os.environ["CDSAPI_KEY"]`, `getpass.getpass()`, or `--cds-key`.

2. **T4 GPU (16 GB) Out-of-Memory on GraphCast `operational` (`0.25°`)**
   - **Fix:** `colab/run_model.py` already sets `XLA_PYTHON_CLIENT_PREALLOCATE=false` and keeps `--batch-size 1`. Run models via `!python colab/run_model.py` (subprocess) rather than importing multiple frameworks into one Jupyter kernel. If T4 still OOMs, switch to `--variant small` (`1.0°`) or connect an **L4 (24 GB)** / **A100 (40 GB)** Colab runtime.

3. **`cfgrib` / `eccodes` import error**
   - **Fix:** Re-run `!python colab/setup_colab.py --profile all` so `libeccodes0` and `eccodes`/`cfgrib` are installed on the fresh Colab VM.

4. **`xarray` version error (`> 2026.2.0`)**
   - **Fix:** `requirements-colab.txt` pins `xarray>=2024.1.0,<=2026.2.0`. Re-run `!pip install "xarray<=2026.2.0"`.

5. **CDS ERA5 processing lag (3–5 days)**
   - **Fix:** Copernicus CDS publishes ERA5 ~3–5 days behind today's UTC date. Avoid requesting the most recent 5 days, or re-run `common/submit_cds_year.py` later.

6. **Colab Runtime Disconnected Mid-Run**
   - **Fix:** Keep `USE_GOOGLE_DRIVE = True` (or copy completed `outputs/` folders to Drive after each model run). For CDS downloads, `common/submit_cds_year.py` saves job IDs in `era5_pending_jobs.json` and skips completed `.grib` files automatically on re-run.
