#!/usr/bin/env bash
# Read-only Linux HPC environment probe for AIWP_test.
# Inspects Python versions, NVIDIA GPUs/VRAM, CUDA driver/toolkit (cuda12 vs cuda13),
# eccodes/ffmpeg/tmux/slurm, RAM, and disk space without modifying anything.
#
# Usage:
#   bash linux_hpc/hpc_probe.sh
#   bash linux_hpc/hpc_probe.sh --save logs/hpc_probe_report.txt

set -u

SAVE_PATH=""
if [ "${1:-}" = "--save" ] && [ -n "${2:-}" ]; then
  SAVE_PATH="$2"
fi

run_probe() {
  echo "============================================================"
  echo "AIWP_test Read-Only HPC Environment Probe"
  echo "Timestamp : $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
  echo "Hostname  : $(hostname 2>/dev/null || echo unknown)"
  echo "Kernel    : $(uname -srm 2>/dev/null || echo unknown)"
  if [ -r /etc/os-release ]; then
    OS_PRETTY=$(grep -E '^PRETTY_NAME=' /etc/os-release | cut -d= -f2- | tr -d '"')
    echo "OS        : ${OS_PRETTY:-unknown}"
  fi
  echo "============================================================"

  echo ""
  echo "[1] CPU, RAM, and Disk"
  echo "  CPU cores : $(nproc 2>/dev/null || echo unknown)"
  if command -v free >/dev/null 2>&1; then
    free -h | sed 's/^/  /'
  fi
  df -h . | sed 's/^/  /'

  echo ""
  echo "[2] Python Versions (Target for GPU wheelhouse: 3.10 - 3.12)"
  for py in python3 python3.8 python3.10 python3.11 python3.12 python3.13 python3.14; do
    if command -v "$py" >/dev/null 2>&1; then
      VER=$("$py" --version 2>&1)
      LOC=$(command -v "$py")
      NOTE=""
      case "$VER" in
        *" 3.13."* | *" 3.14."*)
          NOTE=" [WARNING: incompatible with jax[cuda12]/graphcast wheels!]"
          ;;
        *" 3.8."*)
          NOTE=" [WARNING: too old for earth2studio/FourCastNet; use portable Python 3.11]"
          ;;
        *" 3.10."* | *" 3.11."* | *" 3.12."*)
          NOTE=" [OK for GPU wheelhouse]"
          ;;
      esac
      echo "  $py ($LOC): $VER$NOTE"
    fi
  done
  if [ -x "./python_portable/bin/python3" ]; then
    echo "  ./python_portable/bin/python3: $(./python_portable/bin/python3 --version 2>&1) [BUNDLED PORTABLE]"
  fi
  if [ -x "./.venv/bin/python" ]; then
    echo "  ./.venv/bin/python: $(./.venv/bin/python --version 2>&1) [EXISTING VENV]"
  fi

  echo ""
  echo "[3] GPU & CUDA Probe (cuda12 vs cuda13)"
  PROBED_CUDA="unknown"
  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv 2>/dev/null | sed 's/^/  /'
    SMI_CUDA=$(nvidia-smi 2>/dev/null | grep -oE 'CUDA Version: [0-9]+\.[0-9]+' | head -n1 | awk '{print $3}' || true)
    echo "  nvidia-smi max CUDA: ${SMI_CUDA:-unknown}"
    case "${SMI_CUDA:-}" in
      13.*) PROBED_CUDA="cuda13" ;;
      12.*) PROBED_CUDA="cuda12" ;;
    esac
  else
    echo "  nvidia-smi not found (login node without GPU, or CPU-only node)."
  fi

  if command -v nvcc >/dev/null 2>&1; then
    NVCC_VER=$(nvcc --version 2>/dev/null | grep -oE 'release [0-9]+\.[0-9]+' | awk '{print $2}' || true)
    echo "  nvcc toolkit CUDA  : ${NVCC_VER:-unknown} ($(command -v nvcc))"
    case "${NVCC_VER:-}" in
      13.*) PROBED_CUDA="cuda13" ;;
      12.*) PROBED_CUDA="cuda12" ;;
    esac
  else
    echo "  nvcc not in PATH (CUDA_HOME=${CUDA_HOME:-unset})."
  fi
  echo "  --> Recommended JAX CUDA extra: ${PROBED_CUDA} (pass --cuda ${PROBED_CUDA} if building wheelhouse)"

  echo ""
  echo "[4] System Prerequisites (GRIB / Media / Batch / Terminal)"
  for cmd in grib_ls ffmpeg tmux sbatch squeue git; do
    if command -v "$cmd" >/dev/null 2>&1; then
      echo "  [OK]   $cmd -> $(command -v "$cmd")"
    else
      echo "  [MISS] $cmd not found in PATH"
    fi
  done
  if ldconfig -p 2>/dev/null | grep -q libeccodes; then
    echo "  [OK]   libeccodes shared library found"
  else
    echo "  [INFO] libeccodes not in ldconfig (Python `eccodes` wheel bundles its own shared lib)"
  fi

  echo ""
  echo "[5] Datasets & Cache Footprint"
  if [ -d "./datasets" ]; then
    echo "  datasets/: $(du -sh ./datasets 2>/dev/null | awk '{print $1}')"
  else
    echo "  datasets/: not present yet (run `python common/submit_cds_year.py` first)"
  fi
  if [ -d "./outputs" ]; then
    echo "  outputs/ : $(du -sh ./outputs 2>/dev/null | awk '{print $1}')"
  fi
  echo "============================================================"
}

if [ -n "$SAVE_PATH" ]; then
  mkdir -p "$(dirname "$SAVE_PATH")"
  run_probe | tee "$SAVE_PATH"
  echo "[saved] Probe report written to $SAVE_PATH"
else
  run_probe
fi
