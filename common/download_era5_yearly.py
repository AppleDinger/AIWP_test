"""Sequential standalone global ERA5 downloader (supports --years, --months, --profile, --non-interactive).

Useful for staging one month/year at a time on disk-constrained nodes; for maximum
throughput across 2017-2026 (submitting all CDS requests up front before downloading),
prefer `common/submit_cds_year.py`.
Requires ONLY Python >= 3.8 + `cdsapi`.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from common.download_common import (
    ALL_MONTHS,
    DATA_PROFILES,
    DEFAULT_YEARS,
    download_cds_grib,
    ensure_cds_credentials,
    ensure_cdsapi,
    is_nonempty,
    parse_months_spec,
    parse_years_spec,
    prompt_choice,
    prompt_text,
    resolve_single_grib,
    warn_if_cds_lag_applies,
)
from common.submit_cds_year import collect_tasks_with_tracking
from common.track_era5 import is_tracked_done, mark_downloaded


def _single_exists(datasets_dir: Path, year: int, month: str, ignore_tracking: bool) -> bool:
    if is_nonempty(resolve_single_grib(datasets_dir, year, month)):
        return True
    return (not ignore_tracking) and is_tracked_done(year, month, "single")


def _pressure_exists(datasets_dir: Path, year: int, month: str, ignore_tracking: bool) -> bool:
    monthly_press = datasets_dir / "pressure_levels" / str(year) / f"era5_pressure_{year}_{month}.grib"
    if is_nonempty(monthly_press):
        return True
    return (not ignore_tracking) and is_tracked_done(year, month, "pressure")


def verify_months(datasets_dir: Path, year: int, months: list[str], ignore_tracking: bool = False) -> bool:
    missing: list[str] = []
    for m in months:
        if not _single_exists(datasets_dir, year, m, ignore_tracking):
            missing.append(str(datasets_dir / "single_levels" / str(year) / f"era5_single_{year}_{m}.grib"))
        if not _pressure_exists(datasets_dir, year, m, ignore_tracking):
            missing.append(str(datasets_dir / "pressure_levels" / str(year) / f"era5_pressure_{year}_{m}.grib"))

    if missing:
        print(f"[FAIL] {year} months {months} incomplete ({len(missing)} missing/empty):")
        for item in missing:
            print(f"  - {item}")
        return False

    print(f"[PASS] {year} months {months} complete (single + pressure GRIBs verified)")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Sequential standalone global ERA5 single + pressure GRIB downloader.")
    parser.add_argument("--years", type=str, default=None, help="all (2017-2026), range, or comma list")
    parser.add_argument("--months", type=str, default=None, help="all (01-12), range, or comma list")
    parser.add_argument("--profile", choices=list(DATA_PROFILES.keys()), default=None)
    parser.add_argument("--datasets-dir", type=Path, default=ROOT_DIR / "datasets")
    parser.add_argument("--cds-key", type=str, default=None)
    parser.add_argument("--ignore-tracking", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--non-interactive", action="store_true")
    args = parser.parse_args()

    if args.years is not None:
        years = parse_years_spec(args.years)
    elif args.non_interactive:
        years = list(DEFAULT_YEARS)
    else:
        raw_y = prompt_text("Years ('all' for 2017-2026, range, or comma list)", default="all")
        years = parse_years_spec(raw_y)

    if args.months is not None:
        months = parse_months_spec(args.months)
    elif args.non_interactive:
        months = list(ALL_MONTHS)
    else:
        raw_m = prompt_text("Months ('all' for 01-12, range, or comma list)", default="all")
        months = parse_months_spec(raw_m)

    profile = args.profile
    if profile is None:
        if args.non_interactive:
            profile = "all"
        else:
            profile = prompt_choice(
                "Select global ERA5 variable/level profile:",
                [(k, v["description"]) for k, v in DATA_PROFILES.items()],
                default_key="all",
            )

    tasks = collect_tasks_with_tracking(
        args.datasets_dir,
        years=years,
        months=months,
        profile=profile,
        ignore_tracking=args.ignore_tracking,
        non_interactive=args.non_interactive,
    )
    if not tasks:
        print(f"[skip] All requested global ERA5 files for years={years[0]}..{years[-1]} months={months} are complete or confirmed transferred.")
        return 0

    warn_if_cds_lag_applies(years, months)

    if args.dry_run:
        for ds, _, dest, _ in tasks:
            print(f"[dry-run] {ds} -> {dest}")
        print("\n[DRY-RUN] Stopped.")
        return 0

    ensure_cdsapi()
    ensure_cds_credentials(cds_key=args.cds_key, non_interactive=args.non_interactive)
    import cdsapi
    client = cdsapi.Client()

    for ds, req, dest, (yr, kind, m) in tasks:
        if download_cds_grib(client, ds, req, dest, dry_run=False):
            mark_downloaded(yr, m, kind)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
