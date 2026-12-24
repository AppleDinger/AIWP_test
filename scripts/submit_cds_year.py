"""Submit all missing monthly CDS requests (single + pressure) for a year concurrently.

For a selected year (e.g. 2017):
  - Checks `datasets/single_levels/era5_single_<YEAR>.grib` and monthly files
    `datasets/single_levels/<YEAR>/era5_single_<YEAR>_<MM>.grib` +
    `datasets/pressure_levels/<YEAR>/era5_pressure_<YEAR>_<MM>.grib`.
  - Skips any file already present and non-empty (deduplication).
  - Submits all remaining requests (up to 24: 12 single + 12 pressure) at once
    using a thread pool so they queue and run concurrently on CDS.
  - Opens a GUI with a Year dropdown and a "Years requested / on disk" note
    (falls back to terminal prompts with `--no-gui` or headless environments).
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

from download_common import ROOT_DIR, ensure_cds_credentials, ensure_cdsapi, gui_available, is_nonempty
from track_era5 import is_tracked_done, mark_downloaded

REQUESTED_LOG = ROOT_DIR / "era5_requested_years.json"

ALL_MONTHS = [f"{m:02d}" for m in range(1, 13)]
ALL_DAYS = [f"{d:02d}" for d in range(1, 32)]
ALL_HOURS = [f"{h:02d}:00" for h in range(24)]
PRESSURE_LEVELS_13 = [
    "50", "100", "150", "200", "250", "300",
    "400", "500", "600", "700", "850", "925", "1000",
]
SINGLE_VARS = [
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "2m_dewpoint_temperature",
    "2m_temperature",
    "mean_sea_level_pressure",
    "sea_surface_temperature",
    "surface_pressure",
    "total_precipitation",
]
PRESSURE_VARS = [
    "geopotential",
    "specific_humidity",
    "temperature",
    "u_component_of_wind",
    "v_component_of_wind",
    "vertical_velocity",
]


def _load_requested_years() -> list[int]:
    if not REQUESTED_LOG.exists():
        return []
    try:
        return sorted({int(y) for y in json.loads(REQUESTED_LOG.read_text(encoding="utf-8"))})
    except Exception:
        return []


def _record_requested_year(year: int) -> None:
    REQUESTED_LOG.parent.mkdir(parents=True, exist_ok=True)
    years = sorted(set(_load_requested_years()) | {year})
    REQUESTED_LOG.write_text(json.dumps(years), encoding="utf-8")


def _year_summary_lines(datasets_dir: Path) -> str:
    lines: list[str] = []
    req_years = _load_requested_years()
    for y in range(2017, 2027):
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


def _build_year_tasks(datasets_dir: Path, year: int) -> list[tuple[str, dict, Path]]:
    y_str = str(year)
    tasks: list[tuple[str, dict, Path]] = []
    full_single = is_nonempty(datasets_dir / "single_levels" / f"era5_single_{year}.grib")

    for m in ALL_MONTHS:
        if not full_single and not is_tracked_done(year, m, "single"):
            sp = datasets_dir / "single_levels" / y_str / f"era5_single_{year}_{m}.grib"
            if not is_nonempty(sp):
                tasks.append((
                    "reanalysis-era5-single-levels",
                    {
                        "product_type": ["reanalysis"],
                        "variable": SINGLE_VARS,
                        "year": [y_str],
                        "month": [m],
                        "day": ALL_DAYS,
                        "time": ALL_HOURS,
                        "data_format": "grib",
                        "download_format": "unarchived",
                    },
                    sp,
                    ("single", m),
                ))

        pp = datasets_dir / "pressure_levels" / y_str / f"era5_pressure_{year}_{m}.grib"
        if not is_tracked_done(year, m, "pressure") and not is_nonempty(pp):
            tasks.append((
                "reanalysis-era5-pressure-levels",
                {
                    "product_type": ["reanalysis"],
                    "variable": PRESSURE_VARS,
                    "year": [y_str],
                    "month": [m],
                    "day": ALL_DAYS,
                    "time": ALL_HOURS,
                    "pressure_level": PRESSURE_LEVELS_13,
                    "data_format": "grib",
                    "download_format": "unarchived",
                },
                pp,
                ("pressure", m),
            ))
    return tasks


def _run_one_task(dataset: str, request: dict, dest: Path, year: int, kind: str, month: str) -> Path:
    import cdsapi

    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(".grib.part")
    client = cdsapi.Client()
    print(f"[submit] {dest.name}")
    client.retrieve(dataset, request).download(str(part))
    part.replace(dest)
    mark_downloaded(year, month, kind)
    print(f"[saved] {dest}")
    return dest


def submit_year(year: int, max_workers: int = 24, dry_run: bool = False) -> bool:
    datasets_dir = ROOT_DIR / "datasets"
    tasks = _build_year_tasks(datasets_dir, year)
    if not tasks:
        print(f"[skip] All 24 monthly datasets for {year} already exist.")
        return True

    print(f"\n=== Submitting {len(tasks)} CDS request(s) for {year} (workers={min(max_workers, len(tasks))}) ===")
    if dry_run:
        for ds, _, dest, _ in tasks:
            print(f"[dry-run] {ds} -> {dest}")
        return True

    ensure_cdsapi()
    ensure_cds_credentials()
    try:
        socket.getaddrinfo("cds.climate.copernicus.eu", 443)
    except OSError as exc:
        print(f"[FAIL] Cannot resolve cds.climate.copernicus.eu ({exc}). Check your internet/DNS/VPN connection.")
        return False

    _record_requested_year(year)

    errors: list[tuple[Path, Exception]] = []
    with ThreadPoolExecutor(max_workers=min(max_workers, len(tasks))) as pool:
        futs = {}
        for idx, (ds, req, dest, (kind, m)) in enumerate(tasks):
            if idx > 0:
                time.sleep(0.25)
            futs[pool.submit(_run_one_task, ds, req, dest, year, kind, m)] = dest
        for fut in as_completed(futs):
            dest = futs[fut]
            try:
                fut.result()
            except Exception as exc:
                print(f"[ERROR] {dest.name}: {exc}")
                errors.append((dest, exc))

    if errors:
        print(f"\n[FAIL] {len(errors)} request(s) failed for {year}. Re-run to resume remaining files.")
        return False
    print(f"\n[PASS] ALL DOWNLOADS COMPLETE for {year}!")
    return True


def _prompt_year_gui(datasets_dir: Path) -> int:
    import tkinter as tk
    from tkinter import messagebox, ttk

    root = tk.Tk()
    root.title("CDS Parallel Year Submitter (24 Monthly Requests)")
    root.resizable(False, False)
    frm = ttk.Frame(root, padding=16)
    frm.grid(sticky="nsew")

    ttk.Label(frm, text="Years Requested / On Disk:", font=("Segoe UI", 9, "bold")).grid(row=0, column=0, sticky="w")
    note = ttk.Label(frm, text=_year_summary_lines(datasets_dir), foreground="#1d4ed8", justify="left")
    note.grid(row=1, column=0, columnspan=2, sticky="w", pady=(4, 12))

    ttk.Label(frm, text="Select Year to Submit (all missing months at once):", font=("Segoe UI", 10, "bold")).grid(
        row=2, column=0, columnspan=2, sticky="w", pady=(0, 6)
    )
    year_var = tk.StringVar(value="2017")
    ttk.Combobox(frm, textvariable=year_var, values=[str(y) for y in range(2017, 2027)], state="readonly", width=18).grid(
        row=3, column=0, sticky="w", pady=(0, 14)
    )

    result: dict[str, int] = {"year": 0}

    def _go() -> None:
        result["year"] = int(year_var.get())
        root.destroy()

    def _cancel() -> None:
        root.destroy()

    btns = ttk.Frame(frm)
    btns.grid(row=4, column=0, columnspan=2, sticky="e")
    ttk.Button(btns, text="Cancel (0)", command=_cancel).grid(row=0, column=0, padx=(0, 8))
    ttk.Button(btns, text="Submit All 24 Requests", command=_go).grid(row=0, column=1)
    root.mainloop()
    return result["year"]


def main() -> int:
    parser = argparse.ArgumentParser(description="Submit all missing monthly CDS requests for a year concurrently.")
    parser.add_argument("--year", type=int, default=None, help="Target year (prompts via GUI/terminal if omitted)")
    parser.add_argument("--workers", type=int, default=6, help="Concurrent CDS requests (default: 6)")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-gui", action="store_true")
    args = parser.parse_args()

    datasets_dir = ROOT_DIR / "datasets"
    use_gui = (not args.no_gui) and gui_available()

    year = args.year
    if year is None:
        if use_gui:
            year = _prompt_year_gui(datasets_dir)
        else:
            print("\nYears Requested / On Disk:")
            print(_year_summary_lines(datasets_dir))
            raw = input("\nEnter year to submit all 24 monthly requests (e.g. 2017), or 0 to cancel: ").strip()
            year = int(raw) if raw.isdigit() else 0

    if not year:
        print("Cancelled.")
        return 0

    ok = submit_year(year, max_workers=args.workers, dry_run=args.dry_run)
    if not args.dry_run and use_gui:
        import tkinter as tk
        from tkinter import messagebox
        r = tk.Tk(); r.withdraw()
        if ok:
            messagebox.showinfo("Complete", f"ALL DOWNLOADS COMPLETE for {year}!", parent=r)
        else:
            messagebox.showwarning("Partial", f"Some requests failed for {year}. Re-run to resume.", parent=r)
        r.destroy()
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
