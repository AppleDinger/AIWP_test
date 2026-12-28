"""Submit all missing monthly CDS requests (single + pressure) for 1 or more years concurrently.

Supports single-year mode (`--year 2017`) and full 10-year mode (`--years 2017-2026`).
With `--all-models`, downloads the complete 0.25-deg dataset compatible with ALL GraphCast
models (`GraphCast` 37-level, `GraphCast_operational` 13-level, and `GraphCast_small` 1.0-deg):
  - Single levels: hourly (`00:00..23:00`) for exact 6-hour `total_precipitation_6hr`
  - Pressure levels: 6-hourly (`00/06/12/18`) across all 37 pressure levels (`1..1000` hPa)
  - Static 0.25-deg mask (`era5_static_025.grib`): `geopotential` + `land_sea_mask`
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import socket
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from download_common import (
    ALL_HOURS,
    ALL_MONTHS,
    HOURS_6H,
    PRESSURE_LEVELS_13,
    PRESSURE_LEVELS_37,
    ROOT_DIR,
    build_era5_request,
    build_static_era5_request,
    download_cds_grib,
    ensure_cds_credentials,
    ensure_cdsapi,
    gui_available,
    is_nonempty,
)
from track_era5 import is_tracked_done, mark_downloaded

REQUESTED_LOG = ROOT_DIR / "era5_requested_years.json"
DEFAULT_YEARS = list(range(2017, 2027))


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


def parse_years_spec(spec: str) -> list[int]:
    """Parse `--years` values like '2017-2026', '2017,2018,2020', or 'all'."""
    s = spec.strip().lower()
    if s in ("all", "10yr", "10years"):
        return list(DEFAULT_YEARS)
    years: set[int] = set()
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            start, end = int(a.strip()), int(b.strip())
            if end < start:
                raise ValueError(f"Invalid year range '{part}': end < start.")
            years.update(range(start, end + 1))
        else:
            years.add(int(part))
    if not years:
        raise ValueError(f"No valid years parsed from '{spec}'.")
    return sorted(years)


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
            lines.append(f"{y}: single {s_cnt}/12, pressure {p_cnt}/12{tag}")
    return "\n".join(lines) if lines else "No years requested or downloaded yet."


def _build_year_tasks(
    datasets_dir: Path,
    year: int,
    pressure_levels: list[str],
    single_hours: list[str],
    ignore_tracking: bool = False,
    force: bool = False,
) -> list[tuple[str, dict, Path, tuple[int, str, str]]]:
    y_str = str(year)
    tasks: list[tuple[str, dict, Path, tuple[int, str, str]]] = []
    full_single = (not ignore_tracking) and is_nonempty(datasets_dir / "single_levels" / f"era5_single_{year}.grib")

    for m in ALL_MONTHS:
        sp = datasets_dir / "single_levels" / y_str / f"era5_single_{year}_{m}.grib"
        s_tracked = (not ignore_tracking) and is_tracked_done(year, m, "single")
        if not full_single and not s_tracked and (force or not is_nonempty(sp)):
            ds_s, req_s = build_era5_request("single", year, [m], hours=single_hours)
            tasks.append((ds_s, req_s, sp, (year, "single", m)))

        pp = datasets_dir / "pressure_levels" / y_str / f"era5_pressure_{year}_{m}.grib"
        p_tracked = (not ignore_tracking) and is_tracked_done(year, m, "pressure")
        if not p_tracked and (force or not is_nonempty(pp)):
            ds_p, req_p = build_era5_request(
                "pressure", year, [m], hours=HOURS_6H, pressure_levels=pressure_levels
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


def submit_years(
    years: list[int],
    max_workers: int = 6,
    dry_run: bool = False,
    datasets_dir: Path | None = None,
    pressure_levels: list[str] | None = None,
    single_hours: list[str] | None = None,
    include_static: bool = False,
    ignore_tracking: bool = False,
    force: bool = False,
    cds_key: str | None = None,
    allow_prompt: bool = True,
) -> bool:
    ds_dir = datasets_dir or (ROOT_DIR / "datasets")
    p_levels = pressure_levels or PRESSURE_LEVELS_13
    s_hours = single_hours or HOURS_6H

    tasks: list[tuple[str, dict, Path, tuple[int, str, str]]] = []
    if include_static:
        static_path = ds_dir / "era5_static_025.grib"
        if force or not is_nonempty(static_path):
            ds_st, req_st = build_static_era5_request()
            tasks.append((ds_st, req_st, static_path, (2017, "static", "01")))

    for y in years:
        tasks.extend(
            _build_year_tasks(
                ds_dir,
                y,
                pressure_levels=p_levels,
                single_hours=s_hours,
                ignore_tracking=ignore_tracking,
                force=force,
            )
        )

    if not tasks:
        print(f"[skip] All requested datasets for {years[0]}..{years[-1]} already exist in {ds_dir}.")
        return True

    year_label = f"{years[0]}" if len(years) == 1 else f"{years[0]}-{years[-1]} ({len(years)} years)"
    print(
        f"\n=== Submitting {len(tasks)} CDS request(s) for {year_label} "
        f"(levels={len(p_levels)}, single_hours={len(s_hours)}/day, workers={min(max_workers, len(tasks))}) ==="
    )
    if dry_run:
        for ds, _, dest, _ in tasks:
            print(f"[dry-run] {ds} -> {dest}")
        return True

    ensure_cdsapi()
    ensure_cds_credentials(cds_key=cds_key, allow_prompt=allow_prompt)
    try:
        socket.getaddrinfo("cds.climate.copernicus.eu", 443)
    except OSError as exc:
        print(f"[FAIL] Cannot resolve cds.climate.copernicus.eu ({exc}). Check your internet/DNS/VPN connection.")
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
        print(f"\n[FAIL] {len(errors)} request(s) failed for {year_label}. Re-run to resume remaining files.")
        return False
    print(f"\n[PASS] ALL DOWNLOADS COMPLETE for {year_label}!")
    return True


def submit_year(year: int, max_workers: int = 24, dry_run: bool = False) -> bool:
    return submit_years([year], max_workers=max_workers, dry_run=dry_run)


def _prompt_year_gui(datasets_dir: Path) -> list[int]:
    import tkinter as tk
    from tkinter import ttk

    root = tk.Tk()
    root.title("CDS Parallel Year Submitter")
    root.resizable(False, False)
    frm = ttk.Frame(root, padding=16)
    frm.grid(sticky="nsew")

    ttk.Label(frm, text="Years Requested / On Disk:", font=("Segoe UI", 9, "bold")).grid(row=0, column=0, sticky="w")
    note = ttk.Label(frm, text=_year_summary_lines(datasets_dir), foreground="#1d4ed8", justify="left")
    note.grid(row=1, column=0, columnspan=2, sticky="w", pady=(4, 12))

    ttk.Label(frm, text="Select Year(s) to Submit:", font=("Segoe UI", 10, "bold")).grid(
        row=2, column=0, columnspan=2, sticky="w", pady=(0, 6)
    )
    choices = ["ALL (2017-2026)"] + [str(y) for y in DEFAULT_YEARS]
    year_var = tk.StringVar(value=choices[0])
    ttk.Combobox(frm, textvariable=year_var, values=choices, state="readonly", width=22).grid(
        row=3, column=0, sticky="w", pady=(0, 14)
    )

    result: dict[str, list[int]] = {"years": []}

    def _go() -> None:
        val = year_var.get()
        result["years"] = list(DEFAULT_YEARS) if val.startswith("ALL") else [int(val)]
        root.destroy()

    def _cancel() -> None:
        root.destroy()

    btns = ttk.Frame(frm)
    btns.grid(row=4, column=0, columnspan=2, sticky="e")
    ttk.Button(btns, text="Cancel (0)", command=_cancel).grid(row=0, column=0, padx=(0, 8))
    ttk.Button(btns, text="Submit Requests", command=_go).grid(row=0, column=1)
    root.mainloop()
    return result["years"]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Submit missing monthly CDS ERA5 requests for 1 year or 10 years (2017-2026) concurrently."
    )
    parser.add_argument("--year", type=int, default=None, help="Single target year (e.g. 2017)")
    parser.add_argument(
        "--years",
        type=str,
        default=None,
        help="Year range or list (e.g. '2017-2026', '2017,2018', or 'all' for 2017-2026)",
    )
    parser.add_argument(
        "--all-models",
        action="store_true",
        help="Download complete data for ALL GraphCast models (37 pressure levels + 24h single levels + static 0.25-deg + ignore local tracking)",
    )
    parser.add_argument(
        "--pressure-levels",
        type=int,
        choices=[13, 37],
        default=None,
        help="Number of ERA5 pressure levels (13 or 37; default: 37 with --all-models, else 13)",
    )
    parser.add_argument(
        "--single-hours",
        choices=["6h", "24h"],
        default=None,
        help="Single-level temporal resolution (default: 24h with --all-models for exact 6h tp, else 6h)",
    )
    parser.add_argument(
        "--datasets-dir",
        type=Path,
        default=ROOT_DIR / "datasets",
        help="Target datasets directory (default: datasets/)",
    )
    parser.add_argument(
        "--cds-key",
        type=str,
        default=None,
        help="36-char CDS API key (useful on HPC without ~/.cdsapirc or .env; or set CDSAPI_KEY)",
    )
    parser.add_argument(
        "--ignore-tracking",
        action="store_true",
        help="Ignore era5_tracking.json and check only files actually present in --datasets-dir",
    )
    parser.add_argument("--force", action="store_true", help="Re-download even if destination files already exist")
    parser.add_argument("--workers", type=int, default=6, help="Concurrent CDS requests (default: 6)")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-gui", action="store_true")
    args = parser.parse_args()

    datasets_dir = args.datasets_dir
    use_gui = (not args.no_gui) and gui_available()

    if args.years is not None:
        years = parse_years_spec(args.years)
    elif args.year is not None:
        years = [args.year]
    else:
        if use_gui:
            years = _prompt_year_gui(datasets_dir)
        else:
            print("\nYears Requested / On Disk:")
            print(_year_summary_lines(datasets_dir))
            raw = input("\nEnter year or range (e.g. 2017 or 2017-2026 or all), or 0 to cancel: ").strip()
            years = [] if raw in ("", "0") else parse_years_spec(raw)

    if not years:
        print("Cancelled.")
        return 0

    n_levels = args.pressure_levels if args.pressure_levels is not None else (37 if args.all_models else 13)
    s_mode = args.single_hours if args.single_hours is not None else ("24h" if args.all_models else "6h")
    pressure_levels = PRESSURE_LEVELS_37 if n_levels == 37 else PRESSURE_LEVELS_13
    single_hours = ALL_HOURS if s_mode == "24h" else HOURS_6H
    ignore_tracking = args.ignore_tracking or args.all_models

    ok = submit_years(
        years=years,
        max_workers=args.workers,
        dry_run=args.dry_run,
        datasets_dir=datasets_dir,
        pressure_levels=pressure_levels,
        single_hours=single_hours,
        include_static=args.all_models,
        ignore_tracking=ignore_tracking,
        force=args.force,
        cds_key=args.cds_key,
        allow_prompt=not args.no_gui,
    )
    if not args.dry_run and use_gui:
        import tkinter as tk
        from tkinter import messagebox
        r = tk.Tk(); r.withdraw()
        label = f"{years[0]}" if len(years) == 1 else f"{years[0]}-{years[-1]}"
        if ok:
            messagebox.showinfo("Complete", f"ALL DOWNLOADS COMPLETE for {label}!", parent=r)
        else:
            messagebox.showwarning("Partial", f"Some requests failed for {label}. Re-run to resume.", parent=r)
        r.destroy()
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
