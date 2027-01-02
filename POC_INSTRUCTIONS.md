# AIWP_test — Google Drive Upload & Colab Free POC Guide (`colab_run`)

Step-by-step Proof of Concept (POC) instructions for:
1. Uploading **1 month** of ERA5 GRIB data from your Windows PC to your **Google Drive** using `common/transfer_to_drive.py`.
2. Running a lightweight **end-to-end 3-model smoke test** on **Colab Free (`1× T4`)** inside **VS Code** before upgrading to Colab Pro.

> **Slow home upload?** Skip Parts 1–2 below and follow **Phase 1 (Colab CPU → Mounted Drive)** in [`COLAB_INSTRUCTIONS.md`](COLAB_INSTRUCTIONS.md) to download 1 month directly on Colab's fast network into Google Drive first, then return here at **Part 3** (switch kernel to GPU and re-mount Drive).

---

## Part 1 — Get Both Credentials in 1 Minute (No Project Setup, Zero Disk Caching)

### A. Google Drive OAuth Access Token (`ya29...`)
1. Open [Google OAuth 2.0 Playground](https://developers.google.com/oauthplayground/).
2. In **Step 1 (Select & authorize APIs)** on the left: expand **`Drive API v3`**, check **`https://www.googleapis.com/auth/drive`**, and click the blue **`Authorize APIs`** button.
3. Sign into whichever **Google Drive account** holds your target storage (e.g., your 5 TB account) → click **Allow / Continue**.
4. In **Step 2 (Exchange authorization code for tokens)** on the left: click the blue **`Exchange authorization code for tokens`** button.
5. Copy the **`Access token`** box (must start with **`ya29.`**, example: `ya29.a0AfH6SM...` — do **not** copy an `AIza...` key).

*(Keep the OAuth Playground tab open! Tokens expire after ~60 minutes; if a large upload spans >1 hour, `transfer_to_drive.py` pauses cleanly and prompts for a new token—click **Refresh access token** in Step 2 and paste the new `ya29...` token to resume from the exact byte offset.)*

### B. Copernicus CDS API Key (`36-character UUID`)
1. Sign in at [https://cds.climate.copernicus.eu/profile](https://cds.climate.copernicus.eu/profile) and accept the **Terms of Use** on an ERA5 dataset **Download** tab once.
2. Copy **only** the 36-char UUID key (example: `12345678-1234-5678-9abc-123456789abc`, **no** `uid:` prefix).

---

## Part 2 — Sync Tracking & Transfer 1 Month to Google Drive (Windows PowerShell)

First, sync `era5_tracking.json` with whatever GRIBs are currently on disk (pass `--datasets-dir <path>` if your GRIBs live in another folder/drive, and `--exact` if you want stale `transferred` flags cleared too):

```powershell
cd C:\Users\ramhm\Desktop\Ram_imp\AIWP_test

# Sync tracking file with datasets\ (clears stale untransferred entries, marks files on disk)
.\.venv\Scripts\python.exe common/track_era5.py --sync

# Or strictly rebuild both downloaded & transferred flags from a specific folder:
# .\.venv\Scripts\python.exe common/track_era5.py --sync --exact --datasets-dir D:\era5_datasets
```

Then upload **1 month** first (example below uses **December 2017**; adjust `--years`, `--months`, and `--datasets-dir` to match your files):

```powershell
# 1. Dry-run preview (makes no changes)
.\.venv\Scripts\python.exe common/transfer_to_drive.py --years 2017 --months 12 --profile all --dry-run

# 2. GUI mode (opens desktop Tkinter form with dropdowns + clickable token links)
# .\.venv\Scripts\python.exe common/transfer_to_drive.py --gui

# 3. Interactive CLI upload (prompts with defaults/examples for CDS key, Drive token ya29..., and Drive folder)
.\.venv\Scripts\python.exe common/transfer_to_drive.py --years 2017 --months 12 --profile all
# Add `--ignore-tracking` if uploading to a fresh Google Drive account when tracking already marked files transferred
```

### Prompt Choices During POC Upload
- **Google Drive Access Token:** paste your `ya29...` token from OAuth Playground (`https://developers.google.com/oauthplayground/`).
- **Target Drive folder:** accept default **`AIWP_data/datasets`**.
- **Delete local copy after verified upload?** answer **`n`** during the POC so local files remain intact.
- Already-downloaded GRIBs under `datasets\single_levels\2017\` and `datasets\pressure_levels\2017\` upload straight to `My Drive/AIWP_data/datasets/...` while preserving the exact directory layout expected by Colab.

---

## Part 3 — Run the POC Smoke Test on Colab Free (`1× T4`) in VS Code

### Step 1 — Connect VS Code to Colab Free
1. Open `AIWP_test` (`colab_run` branch) in **VS Code on Windows 11**.
2. Open [`colab/AIWP_Colab_Runner.ipynb`](colab/AIWP_Colab_Runner.ipynb).
3. Click **Select Kernel** (top-right) → **Colab** → **New Colab Server** → sign in → choose **GPU → T4**.

### Step 2 — Re-Mount Drive & Install Colab Dependencies
Because switching to a GPU server gives you a fresh Colab VM, re-mount your Google Drive first (`Ctrl+Shift+P` → **`Colab: Mount Google Drive to Server...`**, or run Step 1 in [`colab/AIWP_Colab_Runner.ipynb`](colab/AIWP_Colab_Runner.ipynb) with `USE_GOOGLE_DRIVE = True`), then run Steps 2 & 6 in the notebook (or run these cells directly):

```python
# Cell 1: Check GPU/RAM and mount Google Drive (no ya29... token needed)
from pathlib import Path
!nvidia-smi
!free -h
if not Path("/content/drive/MyDrive").exists():
    from google.colab import drive
    drive.mount("/content/drive")
```

```bash
# Cell 2: Clone colab_run branch & install system/Python dependencies (~2-3 min)
!git clone -b colab_run --single-branch https://github.com/AppleDinger/AIWP_test.git /content/AIWP_test
%cd /content/AIWP_test
!python colab/setup_colab.py --profile all
```

### Step 3 — Cache Model Weights on Drive (Once)
For the Free T4 POC, cache `GraphCast_small` + FourCastNet + Pangu into Drive (add `--variant all` or `--variant operational` if also testing `0.25°` GraphCast):

```bash
!python colab/download_weights.py \
  --profile all --variant small \
  --cache-root /content/drive/MyDrive/AIWP_data/outputs \
  --non-interactive
```

### Step 4 — Pre-Flight Schema & File Check (`--check-only`)
Confirm Colab reads your Drive GRIBs cleanly (example window: `2017-12-03 00:00` → `+2d` = Dec 5, 2017):

```bash
!python colab/run_model.py \
  --model graphcast --variant small \
  --range 011217-031217 --init-hour 00 --days 2 --stride-days 2 \
  --datasets-dir /content/drive/MyDrive/AIWP_data/datasets \
  --cache-root /content/drive/MyDrive/AIWP_data/outputs \
  --out-dir /content/drive/MyDrive/AIWP_data/outputs \
  --check-only --non-interactive
```

Expected output: `[PASS] Pre-flight check passed for graphcast (small) | 1 init(s).`

### Step 5 — Run All 3 Models (1-Init, `+2 Days` POC)
```bash
# 1. GraphCast small (1.0 deg, 13L) — safe for Free T4 VRAM & RAM
!python colab/run_model.py \
  --model graphcast --variant small \
  --range 011217-031217 --init-hour 00 --days 2 --stride-days 2 \
  --batch-size 1 --precision bf16 --device auto --seed 0 \
  --datasets-dir /content/drive/MyDrive/AIWP_data/datasets \
  --cache-root /content/drive/MyDrive/AIWP_data/outputs \
  --out-dir /content/drive/MyDrive/AIWP_data/outputs \
  --non-interactive

# 2. FourCastNet SFNO (0.25 deg, 13L)
!python colab/run_model.py \
  --model fourcastnet --variant fcnv2_sm \
  --range 011217-031217 --init-hour 00 --days 2 --stride-days 2 \
  --precision fp16 --device auto --seed 0 \
  --datasets-dir /content/drive/MyDrive/AIWP_data/datasets \
  --cache-root /content/drive/MyDrive/AIWP_data/outputs \
  --out-dir /content/drive/MyDrive/AIWP_data/outputs \
  --non-interactive

# 3. Pangu-Weather (0.25 deg, 13L ONNX)
!python colab/run_model.py \
  --model pangu --variant pangu24_6 \
  --range 011217-031217 --init-hour 00 --days 2 --stride-days 2 \
  --precision fp32 --device auto --seed 0 \
  --datasets-dir /content/drive/MyDrive/AIWP_data/datasets \
  --cache-root /content/drive/MyDrive/AIWP_data/outputs \
  --out-dir /content/drive/MyDrive/AIWP_data/outputs \
  --non-interactive
```

### Step 6 — Run Gated Comparison & Display Plots Inline
Pass `--regrid-to 1.0` when pairing `graphcast --variant small` (`1.0°`) with `fourcastnet`/`pangu` (`0.25°`). *(When you switch to `graphcast --variant operational` `0.25°` on Colab Pro, omit `--regrid-to`.)*

```bash
!python common/compare_and_visualize.py \
  --models graphcast,fourcastnet,pangu \
  --range 011217-031217 --init-hour 00 --days 2 --stride-days 2 \
  --regrid-to 1.0 \
  --anim-vars temp_2m_C,geopotential_500hPa_m2s2 --anim-mode rollout \
  --out-dir /content/drive/MyDrive/AIWP_data/outputs \
  --non-interactive
```

Preview generated visuals inline inside VS Code:
```python
from pathlib import Path
from IPython.display import Image, display

comp_dir = Path("/content/drive/MyDrive/AIWP_data/outputs/comparison/011217_031217_h00_d2_s2")
for name in ("scorecard.png", "lead_rmse_mae_bias.png"):
    p = comp_dir / name
    if p.exists():
        display(Image(filename=str(p)))
```

---

## Part 4 — Pass Criteria Before Upgrading to Colab Pro

- **Drive upload check:** GRIBs appear under `My Drive/AIWP_data/datasets/` and `era5_tracking.json` records `transferred: true`.
- **Colab pipeline check:** `metrics.csv`, `summary.json`, `forecast.nc`, `plots/`, and `comparison/` generate cleanly in Drive.
- **RAM/VRAM check:** Note that Colab Free only provides **~12.7 GB system RAM**; if opening a ~65 GB 37-level pressure GRIB from Drive hits a host RAM limit on Free tier, upgrading to **Colab Pro (L4 or A100 + High-RAM)** resolves both host RAM (~53–83 GB) and `0.25°` GraphCast VRAM.
