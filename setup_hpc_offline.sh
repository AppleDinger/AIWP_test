#!/usr/bin/env bash
# Offline HPC environment installer (no internet / no PyPI access required).
# Works even if `pip` or `_ctypes` is missing from system Python 3.8 when
# portable Python or `wheelhouse/pip-*.whl` was bundled by download_setup_bundle.py.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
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

# Verify critical stdlib modules (_ctypes / ssl / venv)
if ! "$PYTHON_BIN" -c "import ctypes, ssl, sqlite3" 2>/dev/null; then
  echo "[ERROR] $PYTHON_BIN is missing critical stdlib C extensions (e.g. _ctypes / ssl)."
  echo "        On your internet-connected PC, re-run:"
  echo "        python scripts/download_setup_bundle.py --with-portable-python"
  echo "        and transfer python_portable.tar.gz to this HPC."
  exit 1
fi

if [ ! -d "$ROOT_DIR/.venv" ]; then
  echo "[setup] Creating .venv..."
  if ! "$PYTHON_BIN" -m venv "$ROOT_DIR/.venv" 2>/dev/null; then
    "$PYTHON_BIN" -m venv --without-pip "$ROOT_DIR/.venv"
  fi
fi

VENV_PY="$ROOT_DIR/.venv/bin/python"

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

echo "[verify] Running offline smoke tests..."
"$VENV_PY" -m pytest -q
echo "[PASS] Offline HPC environment ready. Activate with: source .venv/bin/activate"
