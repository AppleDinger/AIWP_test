# HPC Execution & Output Guide (`/home/user/vssamy/model_2026`)

Repository: [https://github.com/AppleDinger/AIWP_test](https://github.com/AppleDinger/AIWP_test)

Instructions for installing offline, verifying datasets, running GraphCast inference/evaluation, and storing outputs on the air-gapped HPC under `/home/user/vssamy/model_2026`.

---

## 1. Directory Layout on HPC

Expected layout inside `/home/user/vssamy/model_2026`:

```text
/home/user/vssamy/model_2026/
  .env
  wheelhouse/                      # Offline Linux wheels (*.whl)
  scripts/                         # Evaluation, PoC & schema bridge scripts
  outputs/
    gc_cache/                      # GraphCast .npz checkpoints, stats & era5_2day/
  datasets_2026/                   # Raw ERA5 GRIBs
    single_levels/
      2017/
        era5_single_2017_01.grib
        era5_single_2017_02.grib
    pressure_levels/
      2017/
        era5_pressure_2017_01.grib
```

> **Note:** `scripts/run_eval_study.py` auto-detects `datasets_2026/` if `datasets/` does not exist, and all commands below also pass `--datasets-dir datasets_2026` explicitly.

---

## 2. One-Time Offline Environment Setup

Log in to the HPC and move into the project directory:

```bash
cd /home/user/vssamy/model_2026
```

Load required system modules if your cluster uses them (check with `module avail`), then create and populate `.venv` strictly from `wheelhouse/`:

```bash
# Optional, depending on cluster configuration:
# module load cuda/12.4 eccodes

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --no-index --no-deps wheelhouse/*.whl
```

Verify the offline environment and GPU visibility:

```bash
pytest -q
nvidia-smi
python -c "import jax; print('JAX devices:', jax.devices())"
```

---

## 3. Pre-Flight Check & Quick 2-Day PoC

Before launching a multi-window study, verify all required GRIBs, checkpoints, and normalization stats exist on disk (no network calls):

```bash
cd /home/user/vssamy/model_2026
source .venv/bin/activate

# Pre-flight check for Jan 2017 (adjust --range to match available GRIBs)
python scripts/run_eval_study.py --range 020117-200117 --days 10 --model operational --datasets-dir datasets_2026 --check-only
```

Optional 2-day `GraphCast_small` PoC using the cached demo GRIBs in `outputs/gc_cache/era5_2day/`:

```bash
python scripts/run_graphcast_poc.py --year 2024 --month 01 --day1 01 --day2 02 --steps 4 --cache-dir outputs/gc_cache --out-dir outputs
```

*(Outputs `outputs/graphcast_poc_pred.nc` and `outputs/graphcast_poc_t2m.png`.)*

---

## 4. Running the Evaluation Study (`run_eval_study.py`)

### Direct CLI Mode (no GUI, on an allocated GPU node)

```bash
cd /home/user/vssamy/model_2026
source .venv/bin/activate
MPLBACKEND=Agg python scripts/run_eval_study.py --range 020117-200117 --days 10 --model operational --batch-size 2 --datasets-dir datasets_2026 --cache-dir outputs/gc_cache --out-dir outputs --no-gui
```

### Interactive Terminal Mode (no GUI, on an allocated GPU node)

```bash
MPLBACKEND=Agg python scripts/run_eval_study.py --no-gui --datasets-dir datasets_2026
```

When prompted, enter the date range (`ddmmyy-ddmmyy`, e.g. `020117-200117`), model (`1` = `operational` 0.25°, `2` = `small` 1.0°), window size `x` days, batch size, and GPU parallelism (auto-shards across all detected GPUs if >1 GPU is available).

### Slurm Batch Job (`sbatch`) — Recommended for Full Runs

Create `/home/user/vssamy/model_2026/run_study.slurm`:

```bash
#!/bin/bash
#SBATCH --job-name=graphcast_eval
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=/home/user/vssamy/model_2026/logs/eval_%j.out
#SBATCH --error=/home/user/vssamy/model_2026/logs/eval_%j.err

cd /home/user/vssamy/model_2026
source .venv/bin/activate
mkdir -p logs outputs

# Optional: load cluster modules if required
# module load cuda/12.4 eccodes

python scripts/run_eval_study.py \
  --range 020117-200117 \
  --days 10 \
  --model operational \
  --batch-size 2 \
  --datasets-dir datasets_2026 \
  --cache-dir outputs/gc_cache \
  --out-dir outputs \
  --no-gui
```

Submit and monitor:

```bash
mkdir -p /home/user/vssamy/model_2026/logs
sbatch /home/user/vssamy/model_2026/run_study.slurm
squeue -u $USER
```

### Multi-Node / Slurm Array Sharding (Optional)

For large multi-month or full-year ranges across `N` parallel jobs, pass `--num-shards` and `--shard-id`:

```bash
python scripts/run_eval_study.py \
  --range 010117-311217 \
  --days 10 \
  --model operational \
  --batch-size 2 \
  --num-shards 4 \
  --shard-id ${SLURM_ARRAY_TASK_ID:-0} \
  --out-dir outputs
```

---

## 5. Terminal Glimpse & Transferring Graphs to PC

Because the HPC is terminal-only (no GUI), `run_eval_study.py` prints a **terminal summary table** (mean RMSE, MAE, bias per variable + lead-time RMSE glimpse) directly to stdout / `logs/eval_*.out` and saves all visual outputs headlessly (`Agg` backend) into `/home/user/vssamy/model_2026/outputs/`.

To view the summary JSON directly in the HPC terminal at any time (or when running an older copy of `run_eval_study.py`):

```bash
cat outputs/eval_study_*_summary.json
```

| File | Description |
| :--- | :--- |
| `eval_study_<range>_results.csv` | Per-step `rmse`, `mae`, `bias`, `pred_mean`, `truth_mean` for `t2m_C`, `msl_hPa`, `z500`, `wind10m_ms`, `tp6h_mm` |
| `eval_study_<range>_summary.json` | Aggregated mean metrics per variable |
| `eval_study_<range>_timeseries.png` | Static Prediction vs. ERA5 Truth time-series plot (rendered headlessly) |
| `eval_study_<range>_map.png` | 3×3 spatial map (`Pred` \| `Truth` \| `Error`) for `t2m`, `msl`, and `z500` |
| `eval_study_<range>_interactive.html` | Self-contained offline HTML viewer (open in any PC browser — Smooth, Crop, and RMSE Highlight sliders) |
| `graphcast_poc_pred.nc` / `graphcast_poc_t2m.png` | Single-case PoC prediction NetCDF and 3-panel 2m temperature plot |

To copy the graphs and metrics back to your Windows PC (`cmd`) to view in a browser/image viewer:

```cmd
scp -r <hpc_user>@<hpc_host>:/home/user/vssamy/model_2026/outputs/eval_study_* .\outputs\
```

*(You only need to transfer `eval_study_*` and `graphcast_poc_*` — do not re-copy `outputs/gc_cache/`.)*

---

## 6. HPC Troubleshooting

- **Missing files reported by `--check-only`:** Verify `--datasets-dir` matches your folder name (`datasets` vs `datasets_2026`), and remember a `10`-day window starting `010117` needs `12h` lookback (`2016-12-31 12:00`, i.e., `2016/12` GRIBs) if starting on day 1 of a month—otherwise start the range on day 2 (e.g. `020117-150217`) and end at least `x` days before the last available GRIB date!
- **Out of Memory (GPU OOM):** Lower `--batch-size` to `1` or switch to `--model small` (`1.0°`).
- **Missing `libeccodes` / CUDA library:** Check `module avail` and load the cluster's `cuda` and `eccodes` modules before activating `.venv` or running Python.
