# HPC Execution & Offline Installation Guide

Repository: [https://github.com/AppleDinger/AIWP_test](https://github.com/AppleDinger/AIWP_test)

---

## 1. Offline HPC Environment Installation (No Online `pip` Needed)

After transferring the repository + `wheelhouse/` (+ optional `python_portable.tar.gz`) to your HPC directory:

```bash
cd /path/to/AIWP_test
# Optional cluster modules if available:
# module load cuda/12.4 eccodes

bash setup_hpc_offline.sh
source .venv/bin/activate
```

What [`setup_hpc_offline.sh`](setup_hpc_offline.sh) does automatically:
1. Uses `python_portable.tar.gz` (if present) or system `python3` (e.g. Python 3.8).
2. Verifies `ctypes`, `ssl`, and `sqlite3` are importable.
3. Creates `.venv/`.
4. Installs all packages strictly offline from `wheelhouse/*.whl`—and if `pip` is missing on the HPC, bootstraps `pip` offline via `PYTHONPATH=wheelhouse/pip-*.whl`.
5. Runs `pytest -q` to verify the environment.

---

## 2. Pre-Flight Check Before Submitting Slurm Jobs

Verify model weights and ERA5 GRIBs for a target date range (`ddmmyy-ddmmyy`) without running inference:

```bash
python scripts/run_model.py \
  --model graphcast --variant operational \
  --range 010124-310124 --days 10 --stride-days 10 \
  --check-only --non-interactive
```

---

## 3. Running Models (One Model Per Invocation)

### Interactive Terminal Mode (Guided Prompts)
```bash
python scripts/run_model.py
```

### Non-Interactive Slurm Batch Example (`run_model.slurm`)
```bash
#!/bin/bash
#SBATCH --job-name=aiwp_eval
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/model_%j.out
#SBATCH --error=logs/model_%j.err

set -euo pipefail
cd /path/to/AIWP_test
source .venv/bin/activate
mkdir -p logs

# 1. GraphCast
python scripts/run_model.py \
  --model graphcast --variant operational \
  --range 010124-310124 --init-hour 00 --days 10 --stride-days 10 \
  --batch-size 2 --precision bf16 --device auto --seed 0 \
  --non-interactive

# 2. FourCastNet (requires Python 3.10+/3.11+ with earth2studio)
# python scripts/run_model.py \
#   --model fourcastnet --variant fcnv2_sm \
#   --range 010124-310124 --init-hour 00 --days 10 --stride-days 10 \
#   --precision fp16 --device auto --seed 0 --non-interactive

# 3. Pangu-Weather (ONNX or import friend's NetCDF)
# python scripts/run_model.py \
#   --model pangu --variant pangu24_6 \
#   --range 010124-310124 --init-hour 00 --days 10 --stride-days 10 \
#   --precision fp32 --device auto --seed 0 --non-interactive
```

---

## 4. Multi-Model Comparison & Rolling Animations

Only runs after **all required models** exist for the **exact same `(init_time, lead_hours)` window**:

```bash
python scripts/compare_and_visualize.py \
  --models graphcast,fourcastnet,pangu \
  --range 010124-310124 \
  --init-hour 00 \
  --days 10 \
  --stride-days 10 \
  --anim-vars temp_2m_C,geopotential_500hPa_m2s2 \
  --anim-mode rollout \
  --non-interactive
```

Outputs are written under `outputs/comparison/<tag>/`. See [`docs/COMPARISON_AND_VISUALS.md`](docs/COMPARISON_AND_VISUALS.md).
