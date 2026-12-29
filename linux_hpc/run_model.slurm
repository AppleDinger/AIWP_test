#!/bin/bash
#SBATCH --job-name=aiwp_eval
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/model_%j.out
#SBATCH --error=logs/model_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source .venv/bin/activate
mkdir -p logs

# Prevent XLA from preallocating 90% GPU memory up front
export XLA_PYTHON_CLIENT_PREALLOCATE=false

# Run ONE model per job (uncomment the target model below):

# 1. GraphCast / gc_topmodel (0.25 deg, 13L operational)
python linux_hpc/run_model.py \
  --model graphcast --variant operational \
  --range 010124-310124 --init-hour 00 --days 10 --stride-days 10 \
  --batch-size 1 --precision bf16 --device auto --seed 0 \
  --non-interactive

# 2. FourCastNet / SFNO
# python linux_hpc/run_model.py \
#   --model fourcastnet --variant fcnv2_sm \
#   --range 010124-310124 --init-hour 00 --days 10 --stride-days 10 \
#   --precision fp16 --device auto --seed 0 \
#   --non-interactive

# 3. Pangu-Weather (ONNX)
# python linux_hpc/run_model.py \
#   --model pangu --variant pangu24_6 \
#   --range 010124-310124 --init-hour 00 --days 10 --stride-days 10 \
#   --precision fp32 --device auto --seed 0 \
#   --non-interactive

# 4. Gated comparison + rolling animations (runs only after all 3 models match!)
# python common/compare_and_visualize.py \
#   --models graphcast,fourcastnet,pangu \
#   --range 010124-310124 --init-hour 00 --days 10 --stride-days 10 \
#   --anim-vars temp_2m_C,geopotential_500hPa_m2s2 --anim-mode rollout \
#   --non-interactive
