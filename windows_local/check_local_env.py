"""Windows 11 local environment & 8 GB VRAM / 16 GB RAM safety guard."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from common.env_checks import run_env_checks


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate Windows 11 .venv, GRIB libs, and 8 GB VRAM boundaries.")
    parser.add_argument("--strict-hardware", action="store_true", help="Fail if GPU VRAM < 12 GB or RAM < 24 GB")
    parser.add_argument("--no-venv-check", action="store_true")
    args = parser.parse_args()

    report = run_env_checks(
        mode="windows_local",
        require_venv=not args.no_venv_check,
        strict_windows_hardware=args.strict_hardware,
    )
    report.print_summary("Windows 11 Local Environment Check")
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
