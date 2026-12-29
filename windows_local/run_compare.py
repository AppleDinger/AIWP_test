"""Windows 11 entrypoint for gated multi-model comparison & rolling animations."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from common.compare_and_visualize import main as compare_main
from common.env_checks import EnvCheckReport, check_system_prereqs, is_venv_active


def main() -> int:
    rep = EnvCheckReport()
    if not is_venv_active():
        rep.add_warning(r"Activate Windows .venv first (`.\.venv\Scripts\Activate.ps1`).")
    check_system_prereqs(rep, require_grib=False, require_netcdf=True, require_ffmpeg=False)
    for w in rep.warnings:
        print(f"[WARN] {w}")
    if not rep.ok:
        rep.print_summary("Windows Comparison Check")
        return 1
    return compare_main()


if __name__ == "__main__":
    raise SystemExit(main())
