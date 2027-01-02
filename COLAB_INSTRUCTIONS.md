# Google Colab Instructions (`AIWP_test` — `colab_run` Branch)

**Target Setup:** Windows 11 PC + VS Code + official **Google Colab** extension (`Google.colab`).

**Core Rule — Data First, Models Second:**
1. **Phase 1 (Free CPU Runtime):** Mount your Google Drive and download/store all ERA5 datasets onto Drive first (uses **0 GPU Compute Units**).
2. **Phase 2 (GPU Runtime — T4 / L4 / A100):** Re-mount the same Google Drive, install ML libraries + cache model weights once, run GraphCast / FourCastNet / Pangu, and compare results.

> **Branch note:** This `colab_run` branch removes HPC/Slurm/air-gapped wheelhouse (`wheelhouse/`, `hpc_offline/`, `linux_hpc/`, `windows_local/`) files. Those remain saved on `multi_system` and `HPC_ready`.

---

## 1. How VS Code + Google Drive Mounting Works (Read This First)

1. **Where code runs vs. where your terminal runs:**
   - When you open [`colab/AIWP_Colab_Runner.ipynb`](colab/AIWP_Colab_Runner.ipynb) in VS Code and pick **Select Kernel → Colab**, every notebook cell runs on **Google's cloud Linux VM** (`/content`), **not** on your Windows PC.
   - VS Code's bottom Terminal panel still runs **Windows PowerShell** on your local PC. Put `!` in front of shell commands inside notebook cells (`!nvidia-smi`, `!python ...`) to run them on Colab.

2. **How Google Drive Mounting Works in VS Code (`drive.mount`):**
   - A fresh Colab VM starts with an empty temporary `/content` folder that gets wiped when the session stops.
   - To attach your **5 TB Google Drive** inside the Colab Linux VM (as **`/content/drive/MyDrive/`**), choose **either** method:
     - **Option A (VS Code Command Palette — most reliable in VS Code):** Press `Ctrl+Shift+P` -> run **`Colab: Mount Google Drive to Server...`** (or click Mount Drive in the VS Code Colab panel) and approve Google sign-in in your browser. *(Use this if a notebook cell with `drive.mount` ever hangs or fails to pop up the OAuth window in VS Code.)*
     - **Option B (Inside Cell 1):** Run:
       ```python
       from google.colab import drive
       drive.mount('/content/drive')
       ```
       Approve the Google sign-in/permission popup when prompted.
   - Once mounted, your Google Drive is just a regular Linux folder at **`/content/drive/MyDrive/`** (for example `/content/drive/MyDrive/AIWP_data/datasets`).
   - **No `ya29...` token is needed** when mounting inside Colab—Google sign-in handles Drive authentication automatically for that Google account.
   - **Switching runtimes (CPU → GPU, or next day):** Every time Colab creates a new VM, `/content/drive` starts unmounted again. Your saved data is **still safe in Google Drive**—just re-mount (`/content/drive`) in Step 1 of the new GPU session and everything reappears immediately.

3. **Two Ways to Put Data Into Google Drive (Pick One):**
   - **Method 1 — Download inside Colab directly to mounted Drive (Best for slow home upload):** Mount Drive (`/content/drive`) on a **free CPU** Colab runtime and run `common/submit_cds_year.py --datasets-dir /content/drive/MyDrive/AIWP_data/datasets`. Uses Colab's datacenter bandwidth and **no `ya29...` token**.
   - **Method 2 — Upload existing local GRIBs from Windows PC, OR upload to a *different* Google Drive account:** Run `common/transfer_to_drive.py` in Windows PowerShell (or Colab). Only this standalone script asks for a `ya29...` OAuth Playground access token.

4. **Why `google.colab.userdata` does NOT work in VS Code:**
   - Colab's Secrets sidebar relies on the browser web UI bridge and times out under the VS Code extension. Use `getpass.getpass()`, `os.environ["CDSAPI_KEY"]`, or `--cds-key` per session instead (nothing is cached to disk, so switching CDS accounts is effortless).

---

## 2. One-Time Windows 11 VS Code Setup

1. Install **VS Code** on Windows 11.
2. Open Extensions (`Ctrl+Shift+X`) and install **Google Colab** (`Google.colab`) and **Jupyter** (`ms-toolsai.jupyter`).
3. Clone the `colab_run` branch locally and open it in VS Code:
   ```powershell
   git clone -b colab_run https://github.com/AppleDinger/AIWP_test.git
   cd AIWP_test
   code .
   ```
4. Open [`colab/AIWP_Colab_Runner.ipynb`](colab/AIWP_Colab_Runner.ipynb) in VS Code.

---

## 3. PHASE 1 — Download & Store ERA5 Datasets First (Free CPU Runtime, 0 GPU Units)

Do all ERA5 downloading and Google Drive storage **before** starting a GPU runtime so you never burn paid GPU Compute Units while waiting on Copernicus CDS.

### Step 1 — Connect to a CPU Colab Server & Mount Google Drive
1. Click **Select Kernel** (top-right of the notebook) → **Colab** → **New Colab Server** → choose **CPU** (default/free).
2. *(Recommended in VS Code)* Press `Ctrl+Shift+P` → **`Colab: Mount Google Drive to Server...`** and sign into your Google account, **or** let Cell 1 run `drive.mount('/content/drive')`:
   ```python
   from pathlib import Path
   from google.colab import drive

   if not Path('/content/drive/MyDrive').exists():
       drive.mount('/content/drive')

   DATA_ROOT = Path('/content/drive/MyDrive/AIWP_data')
   DATASETS_DIR = DATA_ROOT / 'datasets'
   OUTPUTS_DIR = DATA_ROOT / 'outputs'
   DATASETS_DIR.mkdir(parents=True, exist_ok=True)
   OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
   print("Drive mounted! Data root:", DATA_ROOT)
   ```
   When finished, check in Drive (web or VS Code Colab file explorer) that `MyDrive/AIWP_data/datasets` was created.

### Step 2 — Clone `colab_run` & Install Lightweight Dataset Dependencies (~5 sec)
```bash
!git clone -b colab_run --single-branch https://github.com/AppleDinger/AIWP_test.git /content/AIWP_test
%cd /content/AIWP_test
!python colab/setup_colab.py --profile datasets
```
*(Notice `--profile datasets` installs ONLY `cdsapi`—no JAX/PyTorch/GRIB install needed yet!)*

### Step 3 — Set Your CDS API Key for This Session
Get your 36-character UUID key from [https://cds.climate.copernicus.eu/profile](https://cds.climate.copernicus.eu/profile) and run:
```python
import getpass, os

key = getpass.getpass("CDS API key: ").strip()
os.environ["CDSAPI_URL"] = "https://cds.climate.copernicus.eu/api"
os.environ["CDSAPI_KEY"] = key
```
*(Not saved to disk—re-run this cell anytime to switch to another CDS account.)*

### Step 4 — Download ERA5 Datasets Straight Into Mounted Google Drive
Download **1–2 months at a time** with `--workers 2` so Google Drive FUSE stays stable on large ~65 GB pressure files. The downloader shows live stages (`[stage:submitted]`, `[stage:accepted]`, `[downloading] % | MB/s | ETA`, `[stage:downloaded]`):

```bash
!python common/submit_cds_year.py \
  --years 2017 --months 12 --profile all \
  --datasets-dir /content/drive/MyDrive/AIWP_data/datasets \
  --workers 2 --non-interactive
```

- **Two-phase batch queueing:** Submits all requests up front, saves job IDs in `era5_pending_jobs.json`, and skips completed `.grib` files automatically if interrupted and re-run.
- **Alternative — Upload from Windows PC or Transfer to a *Different* Google Drive Account:**
  If you already have GRIBs on Windows (fast upload) or want to stream downloads into a different Google Drive account without `drive.mount`, run on Windows or Colab:
  ```powershell
  python common/transfer_to_drive.py
  # Optional: delete local copy after verified upload (`--delete-after-upload`)
  ```
  Prompts for years, months, profile, CDS key, and a single Google Drive OAuth Access Token (`ya29...` from [OAuth Playground](https://developers.google.com/oauthplayground/), `Drive API v3` → `https://www.googleapis.com/auth/drive`), refreshing via prompt on 1h expiry without losing byte progress.
- **Sync `era5_tracking.json` with disk anytime:**
  ```powershell
  python common/track_era5.py --sync
  python common/track_era5.py --sync --exact --datasets-dir D:\era5_datasets
  ```

- Once your `.grib` files appear in `MyDrive/AIWP_data/datasets/single_levels/` and `pressure_levels/`, **Phase 1 is complete**—no heavy ML installs needed on the CPU runtime! Disconnect or switch to GPU below.

---

## 4. PHASE 2 — Model Setup & Inference (GPU Runtime)

Once your ERA5 datasets are safely stored in `/content/drive/MyDrive/AIWP_data/datasets`:

### Step 1 — Switch VS Code Kernel to GPU
- Click **Select Kernel** (top-right) → **Colab** → **New Colab Server** → **GPU**:
  - **Free tier:** `T4` (16 GB VRAM, ~12.7 GB RAM — best for `graphcast --variant small`, `fourcastnet`, `pangu`).
  - **Colab Pro:** `L4` (24 GB VRAM) or `A100` (40/80 GB VRAM) — **toggle High-RAM on** (~53–83 GB RAM) so `cfgrib` handles 80 GB/month GRIBs smoothly.

### Step 2 — Re-Mount Google Drive, Setup ML Packages, & Cache Model Weights
Because switching from CPU → GPU starts a brand-new VM, re-mount Drive first (`Ctrl+Shift+P` → `Colab: Mount Google Drive to Server...` or `drive.mount('/content/drive')`)—all datasets from Phase 1 reappear immediately—then install `--profile all` and cache checkpoints into Drive (once):

```python
from pathlib import Path
from google.colab import drive

if not Path('/content/drive/MyDrive').exists():
    drive.mount('/content/drive')
!nvidia-smi
!df -h /content
```
```bash
!git clone -b colab_run --single-branch https://github.com/AppleDinger/AIWP_test.git /content/AIWP_test
%cd /content/AIWP_test
!python colab/setup_colab.py --profile all --drive-dir /content/drive/MyDrive/AIWP_data
!python colab/download_weights.py \
  --profile all --variant operational \
  --cache-root /content/drive/MyDrive/AIWP_data/outputs \
  --non-interactive
```
*(For a Free T4 `1.0°` POC first, pass `--variant small`; add `--with-demo` only if you want the 2-day `1.0°` CDS demo.)*

### Step 3 — Run One Model at a Time (Batch Full Month/Range in One Call)
Run each model in its own `!python colab/run_model.py` subprocess so GPU VRAM is freed cleanly between models, and pass your full `--range` in one call so `cfgrib` scans each monthly 80 GB Drive GRIB only once:

```bash
# 1. GraphCast / gc_topmodel (use --variant small on Free T4 if 0.25 deg OOMs)
!python colab/run_model.py \
  --model graphcast --variant operational \
  --range 011217-211217 --init-hour 00 --days 10 --stride-days 10 \
  --batch-size 1 --precision bf16 --device auto --seed 0 \
  --datasets-dir /content/drive/MyDrive/AIWP_data/datasets \
  --cache-root /content/drive/MyDrive/AIWP_data/outputs \
  --out-dir /content/drive/MyDrive/AIWP_data/outputs \
  --non-interactive

# 2. FourCastNet / SFNO (0.25 deg 13L, fp16)
!python colab/run_model.py \
  --model fourcastnet --variant fcnv2_sm \
  --range 011217-211217 --init-hour 00 --days 10 --stride-days 10 \
  --precision fp16 --device auto --seed 0 \
  --datasets-dir /content/drive/MyDrive/AIWP_data/datasets \
  --cache-root /content/drive/MyDrive/AIWP_data/outputs \
  --out-dir /content/drive/MyDrive/AIWP_data/outputs \
  --non-interactive

# 3. Pangu-Weather (0.25 deg 13L ONNX cascade, fp32)
!python colab/run_model.py \
  --model pangu --variant pangu24_6 \
  --range 011217-211217 --init-hour 00 --days 10 --stride-days 10 \
  --precision fp32 --device auto --seed 0 \
  --datasets-dir /content/drive/MyDrive/AIWP_data/datasets \
  --cache-root /content/drive/MyDrive/AIWP_data/outputs \
  --out-dir /content/drive/MyDrive/AIWP_data/outputs \
  --non-interactive
```

> **Cross-month `--days` rule:** `--range 011217-211217 --days 10 --stride-days 10` verifies completely within month `12` (`2017-12`), whereas `011217-311217 --days 10` also needs `2018-01` for truth on the Dec 31 init date.

### Step 4 — Run Gated 3-Model Comparison & Preview Plots
*(If pairing `graphcast --variant small` `1.0°` with `0.25°` FourCastNet/Pangu, add `--regrid-to 1.0`.)*

```bash
!python common/compare_and_visualize.py \
  --models graphcast,fourcastnet,pangu \
  --range 011217-211217 --init-hour 00 --days 10 --stride-days 10 \
  --anim-vars temp_2m_C,geopotential_500hPa_m2s2 --anim-mode rollout \
  --out-dir /content/drive/MyDrive/AIWP_data/outputs \
  --non-interactive
```

View generated PNGs directly inside VS Code:
```python
from pathlib import Path
from IPython.display import Image, display

for p in sorted(Path('/content/drive/MyDrive/AIWP_data/outputs/comparison').rglob('*.png')):
    display(Image(filename=str(p)))
```

**Important (Save Compute Units):** When finished, disconnect/delete your GPU runtime in VS Code so idle time does not burn Compute Units.

---

## 5. Colab GPU Tier Reference

| Colab GPU | VRAM | System RAM (typical) | Recommended Models & Settings |
| :--- | :--- | :--- | :--- |
| **T4 (Free)** | 16 GB | ~12.7 GB | `graphcast` (`small` 1.0°), `fourcastnet` (`fcnv2_sm`, `fp16`), `pangu` (`pangu24_6`, `fp32`). `operational` (`0.25°`) is tight on 16 GB VRAM / 12.7 GB RAM. |
| **L4 (Pro)** | 24 GB | ~53 GB (High-RAM) | `graphcast` (`operational` 0.25° 13L, `bf16`), `fourcastnet` (`fcnv2_sm`), `pangu` (`pangu24_6`). |
| **A100 (Pro+)** | 40 / 80 GB | ~83 GB (High-RAM) | All models including full 37-level `graphcast` (`--variant graphcast`, `0.25°`, 37L). |
| **CPU Fallback** | — | ~12.7 GB | Automatic via `--device auto` (best paired with `graphcast --variant small --precision fp32`). |

---

## 6. Troubleshooting (Colab + VS Code Extension)

1. **Drive files seem "gone" after switching CPU → GPU**
   - **Cause:** Switching runtimes creates a new Colab VM where `/content/drive` is unmounted again.
   - **Fix:** Re-run `from google.colab import drive; drive.mount('/content/drive')`—all files on `/content/drive/MyDrive/...` reappear immediately.
2. **`userdata.get()` hangs / times out in VS Code**
   - **Fix:** Never use `google.colab.userdata` in VS Code; use `getpass.getpass()`, `os.environ["CDSAPI_KEY"]`, or `--cds-key`.
3. **T4 Free (16 GB VRAM / ~12.7 GB RAM) OOM**
   - **Fix:** Use `--variant small` (`1.0°`) for GraphCast on Free T4, or upgrade to **Colab Pro L4/A100 + High-RAM** for 80 GB/month `0.25°` GRIBs.
4. **`cfgrib` / `eccodes` or `xarray` version error**
   - **Fix:** Re-run `!python colab/setup_colab.py --profile all` (pins `xarray<=2026.2.0` and installs `libeccodes0`).
5. **CDS ERA5 processing lag (3–5 days)**
   - **Fix:** Avoid requesting the most recent 5 days; completed `.grib` files are automatically skipped on re-run.
