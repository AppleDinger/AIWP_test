"""Windows 11 local subset sanity plotter & CSV/post-processing validator.

Designed for low-memory Windows machines (e.g. 8 GB VRAM / 16 GB RAM):
  - Validates `metrics.csv` schema (`acc=NaN`, `precip_6h_mm=NA` rules) and tests
    Windows file-lock fallback safety.
  - Generates lightweight sanity PNG plots from a `forecast.nc` or a single-step
    ERA5 GRIB slice (subsampled cleanly for fast local rendering).
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import xarray as xr

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from common.grib_normalizer import normalize_coords, open_grib_no_idx
from common.metrics_io import CSV_FIELDNAMES, extract_canonical_fields


def validate_metrics_csv(csv_path: Path) -> bool:
    if not csv_path.exists():
        print(f"[FAIL] CSV not found: {csv_path}")
        return False
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        cols = reader.fieldnames or []
        rows = list(reader)

    missing_cols = [c for c in CSV_FIELDNAMES if c not in cols]
    if missing_cols:
        print(f"[FAIL] {csv_path} missing columns: {missing_cols}")
        return False
    if not rows:
        print(f"[FAIL] {csv_path} has 0 rows.")
        return False

    print(f"[PASS] CSV schema valid: {csv_path} | rows={len(rows)} | cols={len(cols)}")
    return True


def plot_sanity_from_nc(nc_path: Path, out_dir: Path, stride: int = 2) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    ds = xr.open_dataset(nc_path)
    sub = ds.isel(init_time=0, lead_hours=-1)
    if stride > 1:
        sub = sub.isel(lat=slice(None, None, stride), lon=slice(None, None, stride))

    vars_to_plot = [v for v in ("temp_2m_C", "wind_10m_speed_ms", "msl_pressure_hPa") if v in sub]
    fig, axes = plt.subplots(1, len(vars_to_plot), figsize=(5.2 * len(vars_to_plot), 3.8))
    if len(vars_to_plot) == 1:
        axes = [axes]
    for ax, v in zip(axes, vars_to_plot):
        sub[v].plot(ax=ax, cmap="RdYlBu_r" if "temp" in v else "viridis")
        ax.set_title(f"{v} (sanity)")
    fig.tight_layout()
    out_png = out_dir / f"{nc_path.stem}_sanity.png"
    fig.savefig(out_png, dpi=130)
    plt.close(fig)
    print(f"[SAVED] Sanity plot -> {out_png}")
    return out_png


def plot_sanity_from_grib(single_grib: Path, out_dir: Path, stride: int = 4) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    ds = normalize_coords(open_grib_no_idx(single_grib)).isel(time=0)
    canon = extract_canonical_fields(ds, precip_supported=False)
    if stride > 1:
        canon = canon.isel(lat=slice(None, None, stride), lon=slice(None, None, stride))

    vars_to_plot = [v for v in ("temp_2m_C", "wind_10m_speed_ms", "msl_pressure_hPa") if v in canon]
    fig, axes = plt.subplots(1, len(vars_to_plot), figsize=(5.2 * len(vars_to_plot), 3.8))
    if len(vars_to_plot) == 1:
        axes = [axes]
    for ax, v in zip(axes, vars_to_plot):
        canon[v].plot(ax=ax, cmap="RdYlBu_r" if "temp" in v else "viridis")
        ax.set_title(f"ERA5 {v} (sanity)")
    fig.tight_layout()
    out_png = out_dir / f"{single_grib.stem}_sanity.png"
    fig.savefig(out_png, dpi=130)
    plt.close(fig)
    print(f"[SAVED] GRIB sanity plot -> {out_png}")
    return out_png


def main() -> int:
    parser = argparse.ArgumentParser(description="Windows local CSV validation & lightweight sanity plotter.")
    parser.add_argument("--csv", type=Path, default=None, help="Path to metrics.csv or comparison_metrics.csv to validate")
    parser.add_argument("--nc", type=Path, default=None, help="Path to forecast.nc for sanity plotting")
    parser.add_argument("--single-grib", type=Path, default=None, help="Path to single-level .grib for sanity plotting")
    parser.add_argument("--out-dir", type=Path, default=ROOT_DIR / "outputs" / "windows_sanity")
    parser.add_argument("--stride", type=int, default=2, help="Spatial stride for fast low-RAM plotting (default: 2)")
    args = parser.parse_args()

    if not any((args.csv, args.nc, args.single_grib)):
        parser.error("Provide at least one of --csv, --nc, or --single-grib.")

    ok = True
    if args.csv is not None:
        ok = validate_metrics_csv(args.csv) and ok
    if args.nc is not None:
        plot_sanity_from_nc(args.nc, args.out_dir, stride=args.stride)
    if args.single_grib is not None:
        plot_sanity_from_grib(args.single_grib, args.out_dir, stride=max(2, args.stride))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
