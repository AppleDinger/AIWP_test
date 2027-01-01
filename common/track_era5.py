"""Track downloaded and transferred global ERA5 monthly files outside `datasets/`.

Maintains `era5_tracking.json` at the repository root (outside `datasets/` so
the `datasets/` folder can be moved/archived to external drives or cloud storage as-is).
Uses ONLY Python stdlib (+ optional tkinter in GUI mode).
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from common.download_common import ALL_MONTHS, is_nonempty, parse_months_spec, parse_years_spec, prompt_text

TRACKING_FILE = ROOT_DIR / "era5_tracking.json"
YEARS = [str(y) for y in range(2017, 2027)]
_TRACKING_LOCK = threading.Lock()


def _empty_month() -> dict[str, bool]:
    return {
        "single_downloaded": False,
        "single_transferred": False,
        "pressure_downloaded": False,
        "pressure_transferred": False,
    }


def load_tracking(path: Path = TRACKING_FILE) -> dict:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_tracking(data: dict, path: Path = TRACKING_FILE) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def mark_downloaded(year: int | str, month: str, kind: str, path: Path = TRACKING_FILE) -> None:
    """Automatically mark `single_downloaded`, `pressure_downloaded`, or `_static` True."""
    with _TRACKING_LOCK:
        data = load_tracking(path)
        if kind == "static":
            st = data.setdefault("_static", {"downloaded": False, "transferred": False})
            st["downloaded"] = True
        else:
            y_str = str(year)
            y_dict = data.setdefault(y_str, {})
            m_dict = y_dict.setdefault(month, _empty_month())
            m_dict[f"{kind}_downloaded"] = True
        save_tracking(data, path)


def mark_transferred(
    year: int | str,
    month: str,
    kind: str,
    transferred: bool = True,
    path: Path = TRACKING_FILE,
) -> None:
    """Mark `single_transferred`, `pressure_transferred`, or `_static.transferred`."""
    with _TRACKING_LOCK:
        data = load_tracking(path)
        if kind == "static":
            st = data.setdefault("_static", {"downloaded": False, "transferred": False})
            st["transferred"] = transferred
        else:
            y_str = str(year)
            y_dict = data.setdefault(y_str, {})
            m_dict = y_dict.setdefault(month, _empty_month())
            m_dict[f"{kind}_transferred"] = transferred
        save_tracking(data, path)


def mark_all_downloaded_as_transferred(path: Path = TRACKING_FILE) -> int:
    """Mark every currently downloaded entry in `era5_tracking.json` as transferred=True."""
    updated = 0
    with _TRACKING_LOCK:
        data = load_tracking(path)
        st = data.get("_static")
        if isinstance(st, dict) and st.get("downloaded") and not st.get("transferred"):
            st["transferred"] = True
            updated += 1
        for y_str, y_dict in data.items():
            if y_str.startswith("_") or not isinstance(y_dict, dict):
                continue
            for m_dict in y_dict.values():
                if not isinstance(m_dict, dict):
                    continue
                for kind in ("single", "pressure"):
                    if m_dict.get(f"{kind}_downloaded") and not m_dict.get(f"{kind}_transferred"):
                        m_dict[f"{kind}_transferred"] = True
                        updated += 1
        save_tracking(data, path)
    return updated


def get_tracking_status(year: int | str, month: str, kind: str, path: Path = TRACKING_FILE) -> tuple[bool, bool]:
    """Return `(downloaded, transferred)` booleans for `(year, month, kind)` or `static`."""
    data = load_tracking(path)
    if kind == "static":
        st = data.get("_static", {})
        return bool(st.get("downloaded")), bool(st.get("transferred"))
    m_dict = data.get(str(year), {}).get(month, {})
    return bool(m_dict.get(f"{kind}_downloaded")), bool(m_dict.get(f"{kind}_transferred"))


def is_tracked_done(year: int | str, month: str, kind: str, path: Path = TRACKING_FILE) -> bool:
    """Return True if already marked downloaded or transferred in tracking JSON."""
    dl, xfer = get_tracking_status(year, month, kind, path=path)
    return dl or xfer


def sync_from_datasets(
    datasets_dir: Path | None = None,
    path: Path = TRACKING_FILE,
    prune_missing: bool = False,
    clear_missing_transferred: bool = False,
) -> dict:
    """Scan `datasets_dir` and update `downloaded` flags (and optionally prune missing entries)."""
    ds_dir = datasets_dir or (ROOT_DIR / "datasets")
    with _TRACKING_LOCK:
        data = load_tracking(path)
        static_ok = is_nonempty(ds_dir / "era5_static_025.grib")
        if static_ok:
            st = data.setdefault("_static", {"downloaded": False, "transferred": False})
            st["downloaded"] = True
        elif prune_missing and "_static" in data:
            data["_static"]["downloaded"] = False
            if clear_missing_transferred:
                data["_static"]["transferred"] = False
            if not data["_static"]["downloaded"] and not data["_static"]["transferred"]:
                del data["_static"]

        for y_str in YEARS:
            full_single = is_nonempty(ds_dir / "single_levels" / f"era5_single_{y_str}.grib")
            for m in ALL_MONTHS:
                s_ok = full_single or is_nonempty(ds_dir / "single_levels" / y_str / f"era5_single_{y_str}_{m}.grib")
                p_ok = is_nonempty(ds_dir / "pressure_levels" / y_str / f"era5_pressure_{y_str}_{m}.grib")
                if s_ok or p_ok or (y_str in data and m in data[y_str]):
                    m_dict = data.setdefault(y_str, {}).setdefault(m, _empty_month())
                    if s_ok:
                        m_dict["single_downloaded"] = True
                    elif prune_missing:
                        m_dict["single_downloaded"] = False
                        if clear_missing_transferred:
                            m_dict["single_transferred"] = False

                    if p_ok:
                        m_dict["pressure_downloaded"] = True
                    elif prune_missing:
                        m_dict["pressure_downloaded"] = False
                        if clear_missing_transferred:
                            m_dict["pressure_transferred"] = False

                    if prune_missing and not any(m_dict.values()):
                        del data[y_str][m]
            if prune_missing and y_str in data and not data[y_str]:
                del data[y_str]
        save_tracking(data, path)
    return data


def reset_tracking(
    datasets_dir: Path | None = None,
    sync: bool = True,
    path: Path = TRACKING_FILE,
) -> dict:
    """Clear `era5_tracking.json` and optionally re-sync downloaded flags strictly from `datasets_dir`."""
    with _TRACKING_LOCK:
        save_tracking({}, path)
    if sync:
        return sync_from_datasets(datasets_dir=datasets_dir, path=path)
    return {}


def _print_year_table(data: dict, year: str) -> None:
    print(f"\n=== ERA5 Tracking: {year} ({TRACKING_FILE.name}) ===")
    print("Month | Single DL | Single Xfer | Press DL | Press Xfer")
    print("------+-----------+-------------+----------+-----------")
    y_dict = data.get(year, {})
    for m in ALL_MONTHS:
        md = y_dict.get(m, _empty_month())
        print(
            f"  {m}  |    {'Y' if md.get('single_downloaded') else '.'}      |      {'Y' if md.get('single_transferred') else '.'}      |    {'Y' if md.get('pressure_downloaded') else '.'}     |     {'Y' if md.get('pressure_transferred') else '.'}"
        )


def _print_summary_tables(data: dict, year: str | None = None) -> None:
    if year:
        _print_year_table(data, year)
        return
    active_years = sorted(y for y in data if not y.startswith("_") and isinstance(data[y], dict))
    if not active_years:
        print(f"\n=== ERA5 Tracking ({TRACKING_FILE.name}): empty (no files tracked or on disk) ===")
        return
    for y in active_years:
        _print_year_table(data, y)


def _run_gui(path: Path = TRACKING_FILE) -> None:
    import tkinter as tk
    from tkinter import messagebox, ttk

    data = sync_from_datasets(path=path)

    root = tk.Tk()
    root.title("ERA5 Download & Transfer Tracker")
    root.resizable(False, False)
    frm = ttk.Frame(root, padding=16)
    frm.grid(sticky="nsew")

    top = ttk.Frame(frm)
    top.grid(row=0, column=0, columnspan=5, sticky="ew", pady=(0, 10))
    ttk.Label(top, text="Year:", font=("Segoe UI", 10, "bold")).grid(row=0, column=0, sticky="w")
    year_var = tk.StringVar(value="2017")
    year_combo = ttk.Combobox(top, textvariable=year_var, values=YEARS, state="readonly", width=10)
    year_combo.grid(row=0, column=1, padx=(8, 16))

    headers = ["Month", "Single Downloaded", "Single Transferred", "Pressure Downloaded", "Pressure Transferred"]
    for col, text in enumerate(headers):
        ttk.Label(frm, text=text, font=("Segoe UI", 9, "bold")).grid(row=1, column=col, padx=8, pady=(0, 6))

    vars_map: dict[str, dict[str, tk.BooleanVar]] = {}
    for row_idx, m in enumerate(ALL_MONTHS, start=2):
        ttk.Label(frm, text=m, font=("Segoe UI", 9, "bold")).grid(row=row_idx, column=0, pady=2)
        vars_map[m] = {}
        for col_idx, key in enumerate(
            ("single_downloaded", "single_transferred", "pressure_downloaded", "pressure_transferred"), start=1
        ):
            v = tk.BooleanVar(value=False)
            vars_map[m][key] = v
            ttk.Checkbutton(frm, variable=v).grid(row=row_idx, column=col_idx, pady=2)

    def _load_year_into_ui(_evt=None) -> None:
        y_dict = data.get(year_var.get(), {})
        for m in ALL_MONTHS:
            md = y_dict.get(m, _empty_month())
            for key, var in vars_map[m].items():
                var.set(bool(md.get(key, False)))

    def _save_ui_to_data() -> None:
        y_str = year_var.get()
        y_dict = data.setdefault(y_str, {})
        for m in ALL_MONTHS:
            vals = {k: v.get() for k, v in vars_map[m].items()}
            if any(vals.values()) or m in y_dict:
                y_dict[m] = vals
        save_tracking(data, path)

    def _on_year_change(_evt=None) -> None:
        _load_year_into_ui()

    def _sync_btn() -> None:
        nonlocal data
        _save_ui_to_data()
        data = sync_from_datasets(path=path)
        _load_year_into_ui()
        messagebox.showinfo("Synced", "Synced downloaded flags from datasets/.", parent=root)

    def _save_btn() -> None:
        _save_ui_to_data()
        messagebox.showinfo("Saved", f"Saved tracking status to {path.name}.", parent=root)

    year_combo.bind("<<ComboboxSelected>>", _on_year_change)
    _load_year_into_ui()

    btns = ttk.Frame(frm)
    btns.grid(row=14, column=0, columnspan=5, sticky="e", pady=(12, 0))
    ttk.Button(btns, text="Sync from datasets/", command=_sync_btn).grid(row=0, column=0, padx=(0, 8))
    ttk.Button(btns, text="Save", command=_save_btn).grid(row=0, column=1, padx=(0, 8))
    ttk.Button(btns, text="Close", command=lambda: (_save_ui_to_data(), root.destroy())).grid(row=0, column=2)
    root.mainloop()


def main() -> int:
    parser = argparse.ArgumentParser(description="Track downloaded & transferred ERA5 monthly files.")
    parser.add_argument("--year", type=str, default=None, help="Year (e.g. 2017)")
    parser.add_argument("--years", type=str, default=None, help="Years spec for batch marking (e.g. all, 2017-2020)")
    parser.add_argument("--month", type=str, default=None, help="Month (01..12)")
    parser.add_argument("--months", type=str, default=None, help="Months spec for batch marking (e.g. all, 01-06)")
    parser.add_argument("--kind", choices=["single", "pressure", "both", "static"], default=None)
    parser.add_argument("--downloaded", action="store_true", help="Mark downloaded=True")
    parser.add_argument("--transferred", action="store_true", help="Mark transferred=True")
    parser.add_argument("--mark-all-transferred", action="store_true", help="Mark all downloaded entries as transferred=True")
    parser.add_argument("--datasets-dir", type=Path, default=None, help="Datasets folder to scan with --sync (default: datasets/)")
    parser.add_argument("--reset", action="store_true", help="Reset tracking file (pair with --sync to rebuild strictly from disk)")
    parser.add_argument("--exact", action="store_true", help="With --sync, also clear transferred flags for files missing from disk")
    parser.add_argument("--sync", action="store_true", help="Sync tracking flags with datasets/ on disk and exit")
    parser.add_argument("--no-gui", action="store_true", help="Use terminal mode instead of GUI")
    args = parser.parse_args()

    if args.reset:
        data = reset_tracking(datasets_dir=args.datasets_dir, sync=args.sync)
        print(f"[DONE] Reset {TRACKING_FILE.name}" + (" and synced from datasets." if args.sync else " to empty {}."))
        _print_summary_tables(data, args.year)
        return 0

    if args.sync:
        data = sync_from_datasets(
            datasets_dir=args.datasets_dir,
            prune_missing=True,
            clear_missing_transferred=args.exact,
        )
        print(f"[DONE] Synced {TRACKING_FILE.name} with {args.datasets_dir or (ROOT_DIR / 'datasets')}.")
        _print_summary_tables(data, args.year)
        return 0

    if args.mark_all_transferred:
        n = mark_all_downloaded_as_transferred()
        print(f"[DONE] Marked {n} downloaded entry/entries as transferred=True in {TRACKING_FILE.name}.")
        return 0

    if (args.year or args.years) and (args.downloaded or args.transferred):
        target_years = parse_years_spec(args.years) if args.years else [int(args.year)]
        target_months = parse_months_spec(args.months) if args.months else ([args.month.zfill(2)] if args.month else ALL_MONTHS)
        kinds = ["single", "pressure"] if args.kind in (None, "both") else [args.kind]
        for y in target_years:
            for m in target_months:
                for k in kinds:
                    if args.downloaded:
                        mark_downloaded(y, m, k)
                    if args.transferred:
                        mark_transferred(y, m, k)
        data = load_tracking()
        _print_year_table(data, str(target_years[0]))
        return 0

    data = sync_from_datasets()
    y = args.year or prompt_text("Enter year to view", default="2017")
    _print_year_table(data, y)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
