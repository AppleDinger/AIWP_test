#!/usr/bin/env bash
# Air-gapped HPC entrypoint: verifies offline bundle and installs .venv from wheelhouse/.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT_DIR"

echo "[1/2] Installing offline .venv from python_portable + wheelhouse/..."
bash "$ROOT_DIR/linux_hpc/setup_hpc_offline.sh"

echo "[2/2] Verifying air-gapped bundle completeness..."
"$ROOT_DIR/.venv/bin/python" "$ROOT_DIR/hpc_offline/verify_offline_bundle.py"

echo "[PASS] Air-gapped HPC installation verified. Activate with: source .venv/bin/activate"
