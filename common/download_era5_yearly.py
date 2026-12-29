"""Sequential standalone global ERA5 downloader (supports --years, --months, --profile, --non-interactive).

Useful for staging one month/year at a time on disk-constrained nodes; for maximum
throughput across 2017-2026, prefer `common/submit_cds_year.py`.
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
    build_era5_request,
    build_static_era5_request,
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


def download_year_months(
    datasets_dir: Path,
    year: int,
    months: list[str],
    profile: str = "all",
    ignore_tracking: bool = False,
    dry_run: bool = False,
    client=None,
) -> bool:
    cfg = DATA_PROFILES[profile]
    y_str = str(year)

    if cfg["include_static"]:
        static_path = datasets_dir / "era5_static_025.grib"
        if not is_nonempty(static_path):
            ds_st, req_st = build_static_era5_request()
            download_cds_grib(client, ds_st, req_st, static_path, dry_run=dry_run)

    print(f"=== Year: {year} (profile={profile}) ===")
    for m in months:
        if _single_exists(datasets_dir, year, m, ignore_tracking):
            print(f"[skip] single-level {year}-{m} already exists")
        else:
            ds_s, req_s = build_era5_request(
                "single", year, [m], hours=cfg["single_hours"], variables=cfg["single_vars"]
            )
            sp = datasets_dir / "single_levels" / y_str / f"era5_single_{year}_{m}.grib"
            download_cds_grib(client, ds_s, req_s, sp, dry_run=dry_run)
            if not dry_run and is_nonempty(sp):
                mark_downloaded(year, m, "single")

        if _pressure_exists(datasets_dir, year, m, ignore_tracking):
            print(f"[skip] pressure-level {year}-{m} already exists")
        else:
            ds_p, req_p = build_era5_request(
                "pressure",
                year,
                [m],
                hours=cfg["pressure_hours"],
                pressure_levels=cfg["pressure_levels"],
                variables=cfg["pressure_vars"],
            )
            pp = datasets_dir / "pressure_levels" / y_str / f"era5_pressure_{year}_{m}.grib"
            download_cds_grib(client, ds_p, req_p, pp, dry_run=dry_run)
            if not dry_run and is_nonempty(pp):
                mark_downloaded(year, m, "pressure")

    if dry_run:
        return True
    return verify_months(datasets_dir, year, months, ignore_tracking=ignore_tracking)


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

    warn_if_cds_lag_applies(years, months)

    ignore_tracking = args.ignore_tracking or (profile != "pangu")
    client = None
    if not args.dry_run:
        ensure_cdsapi()
        ensure_cds_credentials(cds_key=args.cds_key, non_interactive=args.non_interactive)
        import cdsapi
        client = cdsapi.Client()

    all_ok = True
    for y in years:
        all_ok = download_year_months(
            args.datasets_dir,
            y,
            months,
            profile=profile,
            ignore_tracking=ignore_tracking,
            dry_run=args.dry_run,
            client=client,
        ) and all_ok

    if args.dry_run:
        print("\n[DRY-RUN] Stopped.")
        return 0
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
