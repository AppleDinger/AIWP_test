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

2. **How Google Drive Mounting Works in VS Code (`drive.mount`) — Same Account Only:**
   - A fresh Colab VM starts with an empty temporary `/content` folder that gets wiped when the session stops.
   - `drive.mount('/content/drive')` piggybacks on Colab's own OAuth session and **only mounts the Drive belonging to the exact Google account currently signed into VS Code Colab** (no `ya29...` token is needed, and Google blocks selecting a different account inside `drive.mount`).
   - To attach that signed-in account's Drive at **`/content/drive/MyDrive/`**: press `Ctrl+Shift+P` -> **`Colab: Mount Google Drive to Server...`** (or run `drive.mount('/content/drive')` in Cell 1).
   - **Want to switch which Google account VS Code Colab uses?** Run `Ctrl+Shift+P` -> **`Colab: Sign Out`**, reconnect the kernel, and sign in with your **5 TB Google account**.
   - **Switching runtimes (CPU → GPU, or next day):** Every time Colab creates a new VM, `/content/drive` starts unmounted again. Re-mount `/content/drive` in Step 1 of the new GPU session and your files reappear immediately.

3. **Two Ways to Put Data Into Your 5 TB Google Drive (Pick One):**
   - **Method 1 — Different Google account for 5 TB Drive (`STREAM_TO_SEPARATE_DRIVE = True`, Default in Notebook):** Keep `USE_GOOGLE_DRIVE = False` in Step 1 and run `common/transfer_to_drive.py --workers 1 --upload-workers 1 --sequential --delete-after-upload --yes` in Colab. Uses a `ya29...` OAuth Playground token for your **5 TB account** (regardless of which Google account runs Colab!), streams 1 file at a time in 16 MB resumable API chunks, deletes `/content` temp files right after upload (avoiding DriveFS 112 GB cache limits), and auto-skips files already on Drive after a restart.
   - **Method 2 — Colab itself IS signed into your 5 TB Google account (`USE_GOOGLE_DRIVE = True`):** Mount `/content/drive` and run `/content/AIWP_test/common/submit_cds_year.py --datasets-dir /content/drive/MyDrive/AIWP_data/datasets --workers 1 --yes` (no `ya29...` token needed; keep `--workers 1` so DriveFS does not buffer two huge GRIBs at once).
   - **Method 3 — Upload existing local GRIBs from Windows PC:** Run `python common/transfer_to_drive.py` in Windows PowerShell with your `ya29...` token.

4. **Why `google.colab.userdata` does NOT work in VS Code:**
   - Colab's Secrets sidebar relies on the browser web UI bridge and times out under the VS Code extension. Use `getpass.getpass()`, `os.environ["CDSAPI_KEY"]`, or `--cds-key` per session instead (nothing is cached to disk, so switching CDS accounts is effortless).

---

## 2. How to Get Your 2 Credentials (Step-by-Step Guide for First-Time Users)

Neither credential is saved to disk, so multiple users or accounts can share the notebook cleanly.

### A. Copernicus CDS API Key (`36-character UUID` — Required for ERA5 Downloads)
1. Open **[https://cds.climate.copernicus.eu/profile](https://cds.climate.copernicus.eu/profile)** and sign in (or register for a free ECMWF/CDS account).
2. Open any ERA5 dataset page on CDS (e.g., *ERA5 hourly data on single levels from 1940 to present*) → **Download** tab → scroll to **Terms of use** and click **Accept** (required once per account, otherwise CDS rejects requests).
3. On your **Profile** page, copy **only** the 36-character UUID key:
   - **Correct example:** `12345678-1234-5678-9abc-123456789abc`
   - **Do NOT include** any `uid:` prefix.

### B. Google Drive OAuth Access Token (`ya29...` — Required Only When Saving to a Different 5 TB Drive Account)
1. Open **[https://developers.google.com/oauthplayground/](https://developers.google.com/oauthplayground/)**.
2. In **Step 1 (Select & authorize APIs)** on the left: scroll down → expand **`Drive API v3`** → check **`https://www.googleapis.com/auth/drive`** → click the blue **`Authorize APIs`** button.
3. Sign into the **Google account that owns your destination Drive** (e.g., your 5 TB account) → click **Allow / Continue**.
4. In **Step 2 (Exchange authorization code for tokens)** on the left: click the blue **`Exchange authorization code for tokens`** button.
5. Copy the **`Access token`** box:
   - **Correct example:** `ya29.a0AfH6SM...` (always starts with **`ya29.`**)
   - **Do NOT copy** a read-only Google API key (`AIza...`).
6. **1-hour token expiry tip:** Keep the OAuth Playground browser tab open. If a large download/upload spans >1 hour, `transfer_to_drive.py` pauses cleanly at the exact chunk and asks for a new token—simply click **`Refresh access token`** in Step 2 of that tab, copy the new `ya29...` string, and paste it to resume with zero lost progress.

---

## 3. One-Time Windows 11 VS Code & Desktop GUI Setup

1. Install **VS Code** on Windows 11.
2. Open Extensions (`Ctrl+Shift+X`) and install **Google Colab** (`Google.colab`) and **Jupyter** (`ms-toolsai.jupyter`).
3. Clone the `colab_run` branch locally and open it in VS Code:
   ```powershell
   git clone -b colab_run https://github.com/AppleDinger/AIWP_test.git
   cd AIWP_test
   code .
   ```
4. Open [`colab/AIWP_Colab_Runner.ipynb`](colab/AIWP_Colab_Runner.ipynb) in VS Code (or open it in **Colab Web** directly to interact with dropdowns/checkboxes via `@param` forms).
   - **Desktop GUI dropdowns on Windows/macOS/Linux:** Running `python common/transfer_to_drive.py`, `python common/submit_cds_year.py`, `python colab/download_weights.py`, `python colab/run_model.py`, or `python common/compare_and_visualize.py` interactively on Desktop (or passing `--gui`) opens a native Tkinter form with dropdowns, folder pickers, and clickable credential links!

---

## 4. PHASE 1 — Download & Store ERA5 Datasets First (Free CPU Runtime, 0 GPU Units)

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

### Step 4 — Download ERA5 Datasets & Save to Your 5 TB Google Drive
Use `/content/AIWP_test/...` absolute script paths (safe even if a cell restarts cleanly from `/content`):

- **Option A — Separate 5 TB Google Drive Account (`STREAM_TO_SEPARATE_DRIVE = True`, Recommended):**
  Stages **1 file at a time** on `/content/AIWP_data/datasets` (~15 GB single, then ~65 GB pressure), streams in 16 MB resumable API chunks to any Google Drive account you authorize via `ya29...` token, deletes the local copy immediately (`--sequential --delete-after-upload`), and skips files already present on Drive when resumed:
  ```bash
  !python /content/AIWP_test/common/transfer_to_drive.py \
    --years 2017 --months 12 --profile all \
    --datasets-dir /content/AIWP_data/datasets \
    --drive-folder AIWP_data/datasets \
    --workers 1 --upload-workers 1 --sequential --delete-after-upload --yes
  ```
- **Option B — Same 5 TB Account Mounted at `/content/drive` (`USE_GOOGLE_DRIVE = True`):**
  Download **1 month at a time** with `--workers 1` so DriveFS does not exhaust Colab's ~112 GB root disk cache:
  ```bash
  !python /content/AIWP_test/common/submit_cds_year.py \
    --years 2017 --months 12 --profile all \
    --datasets-dir /content/drive/MyDrive/AIWP_data/datasets \
    --workers 1 --yes
  ```
  - **Two-phase batch queueing:** Submits requests up front, retries transient download drops automatically, and skips completed/already-uploaded files on re-run.
- **Sync `era5_tracking.json` with disk anytime (Windows or Colab):**
  ```powershell
  python common/track_era5.py --sync
  python common/track_era5.py --sync --exact --datasets-dir D:\era5_datasets
  ```

- Once your `.grib` files appear in `MyDrive/AIWP_data/datasets/single_levels/` and `pressure_levels/`, **Phase 1 is complete**—no heavy ML installs needed on the CPU runtime! Disconnect or switch to GPU below.

---

## 5. PHASE 2 — Model Setup & Inference (GPU Runtime)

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

## 6. Colab GPU Tier Reference

| Colab GPU | VRAM | System RAM (typical) | Recommended Models & Settings |
| :--- | :--- | :--- | :--- |
| **T4 (Free)** | 16 GB | ~12.7 GB | `graphcast` (`small` 1.0°), `fourcastnet` (`fcnv2_sm`, `fp16`), `pangu` (`pangu24_6`, `fp32`). `operational` (`0.25°`) is tight on 16 GB VRAM / 12.7 GB RAM. |
| **L4 (Pro)** | 24 GB | ~53 GB (High-RAM) | `graphcast` (`operational` 0.25° 13L, `bf16`), `fourcastnet` (`fcnv2_sm`), `pangu` (`pangu24_6`). |
| **A100 (Pro+)** | 40 / 80 GB | ~83 GB (High-RAM) | All models including full 37-level `graphcast` (`--variant graphcast`, `0.25°`, 37L). |
| **CPU Fallback** | — | ~12.7 GB | Automatic via `--device auto` (best paired with `graphcast --variant small --precision fp32`). |

---

## 7. Troubleshooting (Colab + VS Code Extension)

1. **`python3: can't open file '/content/common/submit_cds_year.py': [Errno 2] No such file or directory`**
   - **Cause:** A kernel restart or Colab timeout reset Jupyter's working directory to `/content` while the repository lives in `/content/AIWP_test` (or recycled the VM).
   - **Fix:** Updated notebook Steps 3–11 auto-clone `/content/AIWP_test` if missing, `os.chdir("/content/AIWP_test")`, and invoke `/content/AIWP_test/...` explicitly. If running commands manually, always pass `/content/AIWP_test/common/...`.
2. **Download stops mid-run / Drive disk shows `112.6 GB` or `15 GB` limit**
   - **Cause:** Colab disconnects idle/sleeping runtimes, OR writing parallel 65 GB pressure files via `/content/drive` DriveFS fills Colab's 112 GB local disk cache / hits a Free 15 GB non-5TB Drive account quota.
   - **Fix:** Set `USE_GOOGLE_DRIVE = False` + `STREAM_TO_SEPARATE_DRIVE = True` (`common/transfer_to_drive.py --workers 1 --upload-workers 1 --sequential --delete-after-upload --yes`). On restart, it automatically checks Google Drive and skips files already uploaded!
3. **Drive files seem "gone" after switching CPU → GPU**
   - **Cause:** Switching runtimes creates a new Colab VM where `/content/drive` is unmounted again.
   - **Fix:** Re-run `from google.colab import drive; drive.mount('/content/drive')` (and ensure you are signed into the account holding or shortcutting `AIWP_data`)—all files on `/content/drive/MyDrive/...` reappear immediately.
4. **`userdata.get()` hangs / times out in VS Code**
   - **Fix:** Never use `google.colab.userdata` in VS Code; use `getpass.getpass()`, `os.environ["CDSAPI_KEY"]`, or `--cds-key`.
5. **T4 Free (16 GB VRAM / ~12.7 GB RAM) OOM**
   - **Fix:** Use `--variant small` (`1.0°`) for GraphCast on Free T4, or upgrade to **Colab Pro L4/A100 + High-RAM** for 80 GB/month `0.25°` GRIBs.
6. **`cfgrib` / `eccodes` or `xarray` version error**
   - **Fix:** Re-run `!python /content/AIWP_test/colab/setup_colab.py --profile all` (pins `xarray<=2026.2.0` and installs `libeccodes0`).
7. **CDS ERA5 processing lag (3–5 days)**
   - **Fix:** Avoid requesting the most recent 5 days; completed `.grib` files are automatically skipped on re-run.
