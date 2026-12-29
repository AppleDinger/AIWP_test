#!/usr/bin/env bash
# Offline Linux HPC environment installer (no internet / no PyPI access required).
# Run `bash linux_hpc/hpc_probe.sh` first to verify CUDA12 vs CUDA13 and Python version.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python3}"

# Prefer bundled portable Python if present (contains full stdlib, _ctypes, libffi, ssl, pip)
if [ -x "$ROOT_DIR/python_portable/bin/python3" ]; then
  PYTHON_BIN="$ROOT_DIR/python_portable/bin/python3"
  echo "[info] Using bundled portable Python: $PYTHON_BIN"
elif [ -f "$ROOT_DIR/python_portable.tar.gz" ]; then
  echo "[info] Extracting python_portable.tar.gz..."
  mkdir -p "$ROOT_DIR/python_portable"
  tar -xzf "$ROOT_DIR/python_portable.tar.gz" -C "$ROOT_DIR/python_portable" --strip-components=1
  PYTHON_BIN="$ROOT_DIR/python_portable/bin/python3"
fi

echo "[info] Python: $($PYTHON_BIN --version)"

# Flag Python 3.13/3.14+ skew early
"$PYTHON_BIN" -c "
import sys
if (sys.version_info.major, sys.version_info.minor) >= (3, 13):
    raise SystemExit('[ERROR] Python 3.13/3.14+ is incompatible with jax[cuda12]/graphcast wheels. Use Python 3.10-3.12 or portable Python 3.11.')
"

# Verify critical stdlib modules (_ctypes / ssl / sqlite3)
if ! "$PYTHON_BIN" -c "import ctypes, ssl, sqlite3" 2>/dev/null; then
  echo "[ERROR] $PYTHON_BIN is missing critical stdlib C extensions (e.g. _ctypes / ssl)."
  echo "        Re-run on an internet-connected Linux node:"
  echo "        python linux_hpc/download_setup_bundle.py --python-version 3.11"
  exit 1
fi

if [ ! -d "$ROOT_DIR/.venv" ]; then
  echo "[setup] Creating .venv..."
  if ! "$PYTHON_BIN" -m venv "$ROOT_DIR/.venv" 2>/dev/null; then
    "$PYTHON_BIN" -m venv --without-pip "$ROOT_DIR/.venv"
  fi
fi

VENV_PY="$ROOT_DIR/.venv/bin/python"

if [ ! -d "$ROOT_DIR/wheelhouse" ] || [ -z "$(ls -A "$ROOT_DIR/wheelhouse"/*.whl 2>/dev/null || true)" ]; then
  echo "[ERROR] wheelhouse/*.whl not found. Build it first with:"
  echo "        python linux_hpc/download_setup_bundle.py --cuda cuda12  # or --cuda cuda13"
  exit 1
fi

# Install completely offline from wheelhouse/ (even if pip is not preinstalled)
if "$VENV_PY" -m pip --version >/dev/null 2>&1; then
  "$VENV_PY" -m pip install --no-index --no-deps "$ROOT_DIR"/wheelhouse/*.whl
else
  PIP_WHL="$(ls "$ROOT_DIR"/wheelhouse/pip-*.whl 2>/dev/null | head -n 1 || true)"
  if [ -z "$PIP_WHL" ]; then
    echo "[ERROR] pip is missing and no wheelhouse/pip-*.whl was found."
    exit 1
  fi
  echo "[setup] Bootstrapping pip offline from $PIP_WHL..."
  PYTHONPATH="$PIP_WHL" "$VENV_PY" -m pip install --no-index --no-deps "$ROOT_DIR"/wheelhouse/*.whl
fi

echo "[check] Running automated version-skew and prerequisite checks..."
"$VENV_PY" -m common.env_checks --mode linux_gpu_run --no-venv-check

echo "[verify] Running offline smoke tests..."
"$VENV_PY" -m pytest -q
echo "[PASS] Offline HPC environment ready. Activate with: source .venv/bin/activate"
