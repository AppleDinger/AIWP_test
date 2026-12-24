"""Interactive monthly ERA5 downloader (single-level + pressure-level).

Designed for disk-constrained staging (e.g. 200 GB local SSD -> 5 TB drive):
prompts for Year and Month(s) in a loop, downloads that month's single-level
and pressure-level GRIBs into `datasets/`, deduplicates against any existing
yearly (`era5_single_<YEAR>.grib`) or monthly GRIBs, verifies completeness,
and loops until the user selects/enters `0` to stop.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from download_common import ROOT_DIR, ensure_cds_credentials, ensure_cdsapi, gui_available, is_nonempty
from track_era5 import is_tracked_done, mark_downloaded


def _single_exists(datasets_dir: Path, year: int, month: str) -> bool:
    yearly_single = datasets_dir / "single_levels" / f"era5_single_{year}.grib"
    monthly_single = datasets_dir / "single_levels" / str(year) / f"era5_single_{year}_{month}.grib"
    return is_nonempty(yearly_single) or is_nonempty(monthly_single) or is_tracked_done(year, month, "single")


def _pressure_exists(datasets_dir: Path, year: int, month: str) -> bool:
    monthly_press = datasets_dir / "pressure_levels" / str(year) / f"era5_pressure_{year}_{month}.grib"
    return is_nonempty(monthly_press) or is_tracked_done(year, month, "pressure")


def verify_months(year: int, months: list[str]) -> bool:
    datasets_dir = ROOT_DIR / "datasets"
    missing: list[str] = []
    for m in months:
        if not _single_exists(datasets_dir, year, m):
            missing.append(str(datasets_dir / "single_levels" / str(year) / f"era5_single_{year}_{m}.grib"))
        if not _pressure_exists(datasets_dir, year, m):
            missing.append(str(datasets_dir / "pressure_levels" / str(year) / f"era5_pressure_{year}_{m}.grib"))

    if missing:
        print(f"[FAIL] {year} months {months} incomplete ({len(missing)} missing/empty):")
        for item in missing:
            print(f"  - {item}")
        return False

    print(f"[PASS] {year} months {months} complete (single + pressure GRIBs verified)")
    return True


def _year_status_summary(year: int) -> str:
    datasets_dir = ROOT_DIR / "datasets"
    yearly_single = is_nonempty(datasets_dir / "single_levels" / f"era5_single_{year}.grib")
    done_months = [
        f"{m:02d}"
        for m in range(1, 13)
        if _single_exists(datasets_dir, year, f"{m:02d}") and _pressure_exists(datasets_dir, year, f"{m:02d}")
    ]
    note = " (full-year single GRIB detected — will skip single-level)" if yearly_single else ""
    return f"Complete months for {year}: {', '.join(done_months) if done_months else 'None'}{note}"


def download_year_months(year: int, months: list[str], dry_run: bool = False) -> bool:
    if not dry_run:
        ensure_cdsapi()
        ensure_cds_credentials()
        from ingest_era5 import ingest_era5_yearly

        ingest_era5_yearly(
            start_year=year,
            end_year=year,
            months=months,
            split_pressure_by_month=True,
            split_single_by_month=True,
            dry_run=False,
        )
        ds_dir = ROOT_DIR / "datasets"
        for m in months:
            if is_nonempty(ds_dir / "single_levels" / f"era5_single_{year}.grib") or is_nonempty(
                ds_dir / "single_levels" / str(year) / f"era5_single_{year}_{m}.grib"
            ):
                mark_downloaded(year, m, "single")
            if is_nonempty(ds_dir / "pressure_levels" / str(year) / f"era5_pressure_{year}_{m}.grib"):
                mark_downloaded(year, m, "pressure")
        return verify_months(year, months)

    try:
        from ingest_era5 import ingest_era5_yearly

        ingest_era5_yearly(
            start_year=year,
            end_year=year,
            months=months,
            split_pressure_by_month=True,
            split_single_by_month=True,
            dry_run=True,
        )
    except ImportError:
        for m in months:
            if _single_exists(ROOT_DIR / "datasets", year, m):
                print(f"[skip] single-level {year}-{m} already exists")
            else:
                print(f"[dry-run] datasets/single_levels/{year}/era5_single_{year}_{m}.grib")
            print(f"[dry-run] datasets/pressure_levels/{year}/era5_pressure_{year}_{m}.grib")
    return True


def _prompt_month_gui(default_year: int) -> tuple[int, list[str]]:
    import tkinter as tk
    from tkinter import messagebox, ttk

    root = tk.Tk()
    root.title("ERA5 Monthly Downloader (Single + Pressure)")
    root.resizable(False, False)
    frm = ttk.Frame(root, padding=16)
    frm.grid(sticky="nsew")

    ttk.Label(frm, text="Select Year & Month to Download (0 to stop):", font=("Segoe UI", 10, "bold")).grid(
        row=0, column=0, columnspan=2, sticky="w", pady=(0, 8)
    )

    ttk.Label(frm, text="Year:").grid(row=1, column=0, sticky="w", pady=4)
    year_var = tk.StringVar(value=str(default_year))
    year_combo = ttk.Combobox(frm, textvariable=year_var, values=[str(y) for y in range(2017, 2027)], width=18)
    year_combo.grid(row=1, column=1, sticky="w", padx=(10, 0), pady=4)

    ttk.Label(frm, text="Month:").grid(row=2, column=0, sticky="w", pady=4)
    month_choices = [f"{m:02d}" for m in range(1, 13)] + ["ALL (01-12)"]
    month_var = tk.StringVar(value="01")
    ttk.Combobox(frm, textvariable=month_var, values=month_choices, state="readonly", width=18).grid(
        row=2, column=1, sticky="w", padx=(10, 0), pady=4
    )

    status_var = tk.StringVar(value=_year_status_summary(default_year))
    ttk.Label(frm, textvariable=status_var, foreground="#1d4ed8", wraplength=380).grid(
        row=3, column=0, columnspan=2, sticky="w", pady=(8, 12)
    )

    def _on_year_change(_evt=None) -> None:
        raw_y = year_var.get().strip()
        if raw_y.isdigit() and len(raw_y) == 4:
            status_var.set(_year_status_summary(int(raw_y)))

    year_combo.bind("<<ComboboxSelected>>", _on_year_change)
    year_combo.bind("<FocusOut>", _on_year_change)

    result: dict = {"year": 0, "months": []}

    def _download() -> None:
        raw_y = year_var.get().strip()
        if not raw_y.isdigit() or len(raw_y) != 4 or not (1940 <= int(raw_y) <= 2030):
            messagebox.showerror("Invalid Year", "Enter a 4-digit year (e.g. 2017..2026).", parent=root)
            return
        m_val = month_var.get().strip()
        months = [f"{m:02d}" for m in range(1, 13)] if m_val.startswith("ALL") else [m_val]
        result["year"] = int(raw_y)
        result["months"] = months
        root.destroy()

    def _stop() -> None:
        result["year"] = 0
        root.destroy()

    btns = ttk.Frame(frm)
    btns.grid(row=4, column=0, columnspan=2, sticky="e")
    ttk.Button(btns, text="Done (0) — Finish", command=_stop).grid(row=0, column=0, padx=(0, 8))
    ttk.Button(btns, text="Download Month", command=_download).grid(row=0, column=1)
    root.mainloop()
    return result["year"], result["months"]


def main() -> int:
    parser = argparse.ArgumentParser(description="Download ERA5 single + pressure GRIBs month-by-month (0 to stop).")
    parser.add_argument("--dry-run", action="store_true", help="Print planned requests without downloading")
    parser.add_argument("--no-gui", action="store_true", help="Force terminal prompts instead of GUI")
    args = parser.parse_args()

    use_gui = (not args.no_gui) and gui_available()
    completed: list[tuple[int, list[str]]] = []
    last_year = 2017

    while True:
        if use_gui:
            year, months = _prompt_month_gui(last_year)
            if year == 0:
                break
        else:
            raw_y = input("\nEnter year (e.g. 2017..2026), or 0 to stop: ").strip()
            if raw_y == "0":
                break
            if not raw_y.isdigit() or len(raw_y) != 4 or not (1940 <= int(raw_y) <= 2030):
                print("Please enter a valid 4-digit year (e.g. 2017) or 0 to stop.")
                continue
            year = int(raw_y)
            print(_year_status_summary(year))
            raw_m = input("Enter month(s) (01..12, comma-separated, or ALL; 0 to cancel): ").strip().upper()
            if raw_m == "0":
                break
            if raw_m == "ALL":
                months = [f"{m:02d}" for m in range(1, 13)]
            else:
                months = [m.strip().zfill(2) for m in raw_m.split(",") if m.strip()]
                if not months or any(not m.isdigit() or not (1 <= int(m) <= 12) for m in months):
                    print("Invalid month(s). Use 01..12 or ALL.")
                    continue

        last_year = year
        if download_year_months(year, months, dry_run=args.dry_run):
            completed.append((year, months))

    if args.dry_run:
        print("\n[DRY-RUN] Stopped.")
        return 0

    if completed:
        all_ok = all(verify_months(y, ms) for y, ms in completed)
        if all_ok:
            print("\n[PASS] ALL DOWNLOADS COMPLETE")
            if use_gui:
                import tkinter as tk
                from tkinter import messagebox
                r = tk.Tk(); r.withdraw()
                messagebox.showinfo("Downloads Complete", "ALL SELECTED MONTHLY DOWNLOADS COMPLETE!", parent=r)
                r.destroy()
            return 0
        return 1

    print("\nNo months downloaded. Exiting.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
