"""Interactive year-by-year ERA5 downloader (single-level + pressure-level).

Prompts for a year in a loop, downloads that full year's single-level and
monthly pressure-level GRIBs into `datasets/`, verifies completeness for that
year, and repeats until the user enters `0` to stop.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from download_common import ROOT_DIR, ensure_cds_credentials, ensure_cdsapi, gui_available, is_nonempty


def verify_year(year: int) -> bool:
    datasets_dir = ROOT_DIR / "datasets"
    missing: list[str] = []

    single = datasets_dir / "single_levels" / f"era5_single_{year}.grib"
    if not is_nonempty(single):
        missing.append(str(single))

    for m in range(1, 13):
        press = datasets_dir / "pressure_levels" / str(year) / f"era5_pressure_{year}_{m:02d}.grib"
        if not is_nonempty(press):
            missing.append(str(press))

    if missing:
        print(f"[FAIL] Year {year} incomplete ({len(missing)} missing/empty):")
        for item in missing:
            print(f"  - {item}")
        return False

    print(f"[PASS] Year {year} complete (1 single-level + 12 pressure-level GRIBs)")
    return True


def download_one_year(year: int, dry_run: bool = False) -> bool:
    if not dry_run:
        ensure_cdsapi()
        ensure_cds_credentials()
        from ingest_era5 import ingest_era5_yearly
        ingest_era5_yearly(start_year=year, end_year=year, dry_run=False)
        return verify_year(year)

    try:
        from ingest_era5 import ingest_era5_yearly
        ingest_era5_yearly(start_year=year, end_year=year, dry_run=True)
    except ImportError:
        print(f"[dry-run] Year {year}: single-level -> datasets/single_levels/era5_single_{year}.grib")
        print(f"[dry-run] Year {year}: 12 monthly pressure-level GRIBs -> datasets/pressure_levels/{year}/")
    return True


def _prompt_year_gui(downloaded_years: list[int]) -> int:
    import tkinter as tk
    from tkinter import messagebox, ttk

    root = tk.Tk()
    root.title("ERA5 Yearly Downloader (Single + Pressure)")
    root.resizable(False, False)
    frm = ttk.Frame(root, padding=16)
    frm.grid(sticky="nsew")

    done_txt = ", ".join(str(y) for y in sorted(downloaded_years)) if downloaded_years else "None yet"
    ttk.Label(frm, text=f"Completed years this session: {done_txt}").grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 10))
    ttk.Label(frm, text="Select or type year to download (0 to stop):", font=("Segoe UI", 10, "bold")).grid(
        row=1, column=0, columnspan=2, sticky="w", pady=(0, 6)
    )

    year_choices = [str(y) for y in range(2017, 2027)] + ["0"]
    year_var = tk.StringVar(value="2024")
    combo = ttk.Combobox(frm, textvariable=year_var, values=year_choices, width=18)
    combo.grid(row=2, column=0, sticky="w", pady=(0, 12))

    result: dict[str, int] = {"year": 0}

    def _download() -> None:
        raw = year_var.get().strip()
        if raw == "0":
            result["year"] = 0
            root.destroy()
            return
        if not raw.isdigit() or len(raw) != 4 or not (1940 <= int(raw) <= 2030):
            messagebox.showerror("Invalid Year", "Enter a 4-digit year (e.g. 2017..2026) or 0 to stop.", parent=root)
            return
        result["year"] = int(raw)
        root.destroy()

    def _stop() -> None:
        result["year"] = 0
        root.destroy()

    btns = ttk.Frame(frm)
    btns.grid(row=3, column=0, columnspan=2, sticky="e")
    ttk.Button(btns, text="Done (0) — Finish", command=_stop).grid(row=0, column=0, padx=(0, 8))
    ttk.Button(btns, text="Download Year", command=_download).grid(row=0, column=1)
    root.mainloop()
    return result["year"]


def main() -> int:
    parser = argparse.ArgumentParser(description="Download ERA5 single + pressure GRIBs year-by-year (0 to stop).")
    parser.add_argument("--dry-run", action="store_true", help="Print planned requests without downloading")
    parser.add_argument("--no-gui", action="store_true", help="Force terminal prompts instead of GUI")
    args = parser.parse_args()

    use_gui = (not args.no_gui) and gui_available()
    downloaded_years: list[int] = []
    while True:
        if use_gui:
            year = _prompt_year_gui(downloaded_years)
            if year == 0:
                break
        else:
            raw = input("\nEnter year to download (e.g. 2017..2026), or 0 to stop: ").strip()
            if raw == "0":
                break
            if not raw.isdigit() or len(raw) != 4:
                print("Please enter a valid 4-digit year (e.g. 2024) or 0 to stop.")
                continue
            year = int(raw)
            if year < 1940 or year > 2030:
                print(f"Year {year} is out of expected ERA5 range (1940-2030).")
                continue

        ok = download_one_year(year, dry_run=args.dry_run)
        if ok and year not in downloaded_years:
            downloaded_years.append(year)

    if args.dry_run:
        print("\n[DRY-RUN] Stopped.")
        return 0

    if downloaded_years:
        all_ok = all(verify_year(y) for y in downloaded_years)
        if all_ok:
            print(f"\n[PASS] ALL DOWNLOADS COMPLETE for years: {sorted(downloaded_years)}")
            if use_gui:
                import tkinter as tk
                from tkinter import messagebox
                r = tk.Tk(); r.withdraw()
                messagebox.showinfo("Downloads Complete", f"ALL DOWNLOADS COMPLETE for years:\n{sorted(downloaded_years)}", parent=r)
                r.destroy()
            return 0
        return 1

    print("\nNo years downloaded. Exiting.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
