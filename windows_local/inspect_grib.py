"""Windows 11 local GRIB inspection & canonical schema check wrapper."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from common.env_checks import EnvCheckReport, check_system_prereqs, is_venv_active
from common.grib_normalizer import main as grib_main


def main() -> int:
    rep = EnvCheckReport()
    if not is_venv_active():
        rep.add_warning(r"Activate Windows .venv first (`.\.venv\Scripts\Activate.ps1`).")
    check_system_prereqs(rep, require_grib=True, require_netcdf=True, require_ffmpeg=False)
    if not rep.ok:
        rep.print_summary("Windows GRIB Prerequisites Check")
        return 1
    return grib_main()


if __name__ == "__main__":
    raise SystemExit(main())
