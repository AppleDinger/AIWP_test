"""Independent first-step global CDS ERA5 downloader (run immediately after cloning).

Requires ONLY Python >= 3.8 + `cdsapi` (`pip install -r requirements-datasets.txt`).
Does NOT import xarray, eccodes, jax, torch, or any ML model backend.
With `--profile all` (default), downloads the complete global 0.25-deg superset
for GraphCast (`gc_topmodel`), FourCastNet, and Pangu-Weather.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import socket
import sys
import time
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
    prompt_confirm,
    prompt_text,
    warn_if_cds_lag_applies,
)
from common.track_era5 import is_tracked_done, mark_downloaded

REQUESTED_LOG = ROOT_DIR / "era5_requested_years.json"


def _load_requested_years() -> list[int]:
    if not REQUESTED_LOG.exists():
        return []
    try:
        return sorted({int(y) for y in json.loads(REQUESTED_LOG.read_text(encoding="utf-8"))})
    except Exception:
        return []


def _record_requested_years(years: list[int]) -> None:
    REQUESTED_LOG.parent.mkdir(parents=True, exist_ok=True)
    merged = sorted(set(_load_requested_years()) | set(years))
    REQUESTED_LOG.write_text(json.dumps(merged), encoding="utf-8")


def _year_summary_lines(datasets_dir: Path) -> str:
    lines: list[str] = []
    req_years = _load_requested_years()
    for y in DEFAULT_YEARS:
        full_single = is_nonempty(datasets_dir / "single_levels" / f"era5_single_{y}.grib")
        s_cnt = 12 if full_single else sum(
            is_nonempty(datasets_dir / "single_levels" / str(y) / f"era5_single_{y}_{m}.grib") for m in ALL_MONTHS
        )
        p_cnt = sum(
            is_nonempty(datasets_dir / "pressure_levels" / str(y) / f"era5_pressure_{y}_{m}.grib") for m in ALL_MONTHS
        )
        if s_cnt or p_cnt or y in req_years:
            tag = " (requested)" if y in req_years else ""
            lines.append(f"  {y}: single {s_cnt}/12, pressure {p_cnt}/12{tag}")
    return "\n".join(lines) if lines else "  No years requested or downloaded in this directory yet."


def _build_tasks(
    datasets_dir: Path,
    years: list[int],
    months: list[str],
    profile: str,
    ignore_tracking: bool = False,
    force: bool = False,
) -> list[tuple[str, dict, Path, tuple[int, str, str]]]:
    cfg = DATA_PROFILES[profile]
    tasks: list[tuple[str, dict, Path, tuple[int, str, str]]] = []

    if cfg["include_static"]:
        static_path = datasets_dir / "era5_static_025.grib"
        if force or not is_nonempty(static_path):
            ds_st, req_st = build_static_era5_request()
            tasks.append((ds_st, req_st, static_path, (2017, "static", "01")))

    for year in years:
        y_str = str(year)
        full_single = (not ignore_tracking) and is_nonempty(datasets_dir / "single_levels" / f"era5_single_{year}.grib")
        for m in months:
            sp = datasets_dir / "single_levels" / y_str / f"era5_single_{year}_{m}.grib"
            s_tracked = (not ignore_tracking) and is_tracked_done(year, m, "single")
            if not full_single and not s_tracked and (force or not is_nonempty(sp)):
                ds_s, req_s = build_era5_request(
                    "single",
                    year,
                    [m],
                    hours=cfg["single_hours"],
                    variables=cfg["single_vars"],
                )
                tasks.append((ds_s, req_s, sp, (year, "single", m)))

            pp = datasets_dir / "pressure_levels" / y_str / f"era5_pressure_{year}_{m}.grib"
            p_tracked = (not ignore_tracking) and is_tracked_done(year, m, "pressure")
            if not p_tracked and (force or not is_nonempty(pp)):
                ds_p, req_p = build_era5_request(
                    "pressure",
                    year,
                    [m],
                    hours=cfg["pressure_hours"],
                    pressure_levels=cfg["pressure_levels"],
                    variables=cfg["pressure_vars"],
                )
                tasks.append((ds_p, req_p, pp, (year, "pressure", m)))
    return tasks


def _run_one_task(
    dataset: str,
    request: dict,
    dest: Path,
    year: int,
    kind: str,
    month: str,
    force: bool = False,
) -> Path:
    import cdsapi

    if force and dest.exists():
        dest.unlink()
    if download_cds_grib(cdsapi.Client(), dataset, request, dest, action_label="submit"):
        if kind in ("single", "pressure"):
            mark_downloaded(year, month, kind)
    return dest


def submit_downloads(
    years: list[int],
    months: list[str],
    profile: str = "all",
    max_workers: int = 6,
    dry_run: bool = False,
    datasets_dir: Path | None = None,
    ignore_tracking: bool = False,
    force: bool = False,
    cds_key: str | None = None,
    non_interactive: bool = False,
) -> bool:
    ds_dir = datasets_dir or (ROOT_DIR / "datasets")
    cfg = DATA_PROFILES[profile]
    tasks = _build_tasks(
        ds_dir,
        years=years,
        months=months,
        profile=profile,
        ignore_tracking=ignore_tracking,
        force=force,
    )

    if not tasks:
        print(f"[skip] All requested global ERA5 files for years={years[0]}..{years[-1]} months={months} already exist in {ds_dir}.")
        return True

    warn_if_cds_lag_applies(years, months)

    year_label = f"{years[0]}" if len(years) == 1 else f"{years[0]}-{years[-1]} ({len(years)}y)"
    print(
        f"\n=== Submitting {len(tasks)} Global CDS request(s) | profile={profile} | years={year_label} | "
        f"months={len(months)} | levels={len(cfg['pressure_levels'])} | single_hours={len(cfg['single_hours'])}/day | "
        f"workers={min(max_workers, len(tasks))} ==="
    )
    if dry_run:
        for ds, _, dest, _ in tasks:
            print(f"[dry-run] {ds} -> {dest}")
        return True

    ensure_cdsapi()
    ensure_cds_credentials(cds_key=cds_key, non_interactive=non_interactive)
    has_proxy = any(os.environ.get(v) for v in ("https_proxy", "HTTPS_PROXY", "http_proxy", "HTTP_PROXY"))
    if not has_proxy:
        try:
            socket.getaddrinfo("cds.climate.copernicus.eu", 443)
        except OSError as exc:
            print(
                f"[FAIL] Cannot resolve cds.climate.copernicus.eu ({exc}). "
                "If this node uses a proxy, set HTTPS_PROXY/https_proxy; if air-gapped, run `python common/submit_cds_year.py` on an internet-connected machine and transfer `datasets/`."
            )
            return False

    _record_requested_years(years)

    errors: list[tuple[Path, Exception]] = []
    with ThreadPoolExecutor(max_workers=min(max_workers, len(tasks))) as pool:
        futs = {}
        for idx, (ds, req, dest, (yr, kind, m)) in enumerate(tasks):
            if idx > 0:
                time.sleep(0.25)
            futs[pool.submit(_run_one_task, ds, req, dest, yr, kind, m, force)] = dest
        for fut in as_completed(futs):
            dest = futs[fut]
            try:
                fut.result()
            except Exception as exc:
                print(f"[ERROR] {dest.name}: {exc}")
                errors.append((dest, exc))

    if errors:
        print(f"\n[FAIL] {len(errors)} request(s) failed. Re-run the same command to resume remaining files.")
        return False
    print(f"\n[PASS] ALL GLOBAL ERA5 DOWNLOADS COMPLETE ({year_label}, {len(months)} months/year, profile={profile})!")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Independent first-step global CDS ERA5 downloader across years/months/model profiles."
    )
    parser.add_argument("--years", type=str, default=None, help="all (2017-2026), range (2017-2020), or list (2017,2024)")
    parser.add_argument("--year", type=int, default=None, help="Single target year shortcut (e.g. 2017)")
    parser.add_argument("--months", type=str, default=None, help="all (01-12), range (01-06), or list (01,07)")
    parser.add_argument(
        "--profile",
        choices=list(DATA_PROFILES.keys()),
        default=None,
        help="Global ERA5 data profile (default: all)",
    )
    parser.add_argument("--datasets-dir", type=Path, default=ROOT_DIR / "datasets", help="Destination datasets directory")
    parser.add_argument("--cds-key", type=str, default=None, help="36-char CDS API key (prompts in terminal if omitted)")
    parser.add_argument("--ignore-tracking", action="store_true", help="Ignore era5_tracking.json and check only disk files")
    parser.add_argument("--force", action="store_true", help="Overwrite existing GRIB files")
    parser.add_argument("--workers", type=int, default=6, help="Concurrent CDS requests (default: 6)")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--non-interactive", action="store_true", help="Never prompt; use defaults or fail on missing key")
    args = parser.parse_args()

    datasets_dir = args.datasets_dir
    if args.years is not None:
        years = parse_years_spec(args.years)
    elif args.year is not None:
        years = [args.year]
    elif args.non_interactive:
        years = list(DEFAULT_YEARS)
    else:
        print("\nCurrent global ERA5 status on disk:")
        print(_year_summary_lines(datasets_dir))
        raw_years = prompt_text(
            "\nYears to download ('all' for 2017-2026, range e.g. '2017-2020', or comma list)",
            default="all",
            validator=lambda s: (parse_years_spec(s), s)[1],
        )
        years = parse_years_spec(raw_years)

    if args.months is not None:
        months = parse_months_spec(args.months)
    elif args.non_interactive:
        months = list(ALL_MONTHS)
    else:
        raw_months = prompt_text(
            "Months to download ('all' for 01-12, range e.g. '01-06', or comma list)",
            default="all",
            validator=lambda s: (parse_months_spec(s), s)[1],
        )
        months = parse_months_spec(raw_months)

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

    ignore_tracking = args.ignore_tracking or (profile in ("all", "graphcast", "fourcastnet"))
    if not args.non_interactive:
        print(
            f"\n[plan] global ERA5 | profile={profile} | years={years[0]}..{years[-1]} ({len(years)}y) | "
            f"months={months} | datasets_dir={datasets_dir} | workers={args.workers}"
        )
        if not prompt_confirm("Proceed with CDS download plan?", default=True):
            print("Cancelled.")
            return 0

    ok = submit_downloads(
        years=years,
        months=months,
        profile=profile,
        max_workers=args.workers,
        dry_run=args.dry_run,
        datasets_dir=datasets_dir,
        ignore_tracking=ignore_tracking,
        force=args.force,
        cds_key=args.cds_key,
        non_interactive=args.non_interactive,
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
