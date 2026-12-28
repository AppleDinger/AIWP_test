"""Import & standardize pre-computed external Pangu-Weather NetCDF outputs into outputs/pangu/."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import xarray as xr

SCRIPTS_DIR = Path(__file__).resolve().parent.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from backends.era5_loader import load_window_raw
from backends.metrics_io import (
    build_forecast_dataset,
    compute_step_metrics,
    extract_canonical_fields,
    infer_domain_info,
)


def _find_nc_files(import_path: Path) -> List[Path]:
    if import_path.is_file():
        return [import_path]
    if import_path.is_dir():
        files = sorted(import_path.rglob("*.nc"))
        if files:
            return files
    raise FileNotFoundError(f"No .nc forecast files found at import path: {import_path}")


def _standardize_external_nc(
    nc_files: Sequence[Path],
    expected_inits: Optional[Sequence[dt.datetime]] = None,
    expected_leads: Optional[Sequence[int]] = None,
) -> Tuple[List[dt.datetime], List[int], List[xr.Dataset]]:
    """Load one multi-init NetCDF or per-init NetCDFs and normalize dims to (time, lat, lon)."""
    dss = [xr.open_dataset(str(p)).load() for p in nc_files]
    ds_all = dss[0] if len(dss) == 1 else xr.concat(dss, dim="init_time")

    if "init_time" in ds_all.dims and "lead_hours" in ds_all.dims:
        init_times = [
            dt.datetime.fromtimestamp(int(np.datetime64(t, "s").astype("int64")), dt.timezone.utc).replace(tzinfo=None)
            for t in ds_all["init_time"].values
        ]
        leads = [int(h) for h in ds_all["lead_hours"].values]
        slices = []
        for idx, t0 in enumerate(init_times):
            sub = ds_all.isel(init_time=idx, drop=True).rename({"lead_hours": "time"})
            vtimes = np.array([np.datetime64(t0 + dt.timedelta(hours=h), "ns") for h in leads], dtype="datetime64[ns]")
            sub = sub.assign_coords(time=vtimes)
            slices.append(extract_canonical_fields(sub, precip_supported=False))
    elif "time" in ds_all.dims:
        # Single-init NetCDF: infer init_time from first time - 6h or attribute
        vtimes = [
            dt.datetime.fromtimestamp(int(np.datetime64(t, "s").astype("int64")), dt.timezone.utc).replace(tzinfo=None)
            for t in ds_all["time"].values
        ]
        attr_init = ds_all.attrs.get("init_time")
        t0 = dt.datetime.fromisoformat(str(attr_init)) if attr_init else (vtimes[0] - dt.timedelta(hours=6))
        init_times = [t0]
        leads = [int((vt - t0).total_seconds() // 3600) for vt in vtimes]
        slices = [extract_canonical_fields(ds_all, precip_supported=False)]
    else:
        raise ValueError(
            "External Pangu NetCDF must have dimensions ('init_time', 'lead_hours', 'lat', 'lon') or ('time', 'lat', 'lon')."
        )

    if expected_inits is not None:
        wanted = set(expected_inits)
        keep_idx = [i for i, t in enumerate(init_times) if t in wanted]
        if not keep_idx:
            raise ValueError(
                f"Imported Pangu NetCDF has init_times {[t.isoformat() for t in init_times]}, "
                f"none matching requested {[t.isoformat() for t in expected_inits]}."
            )
        init_times = [init_times[i] for i in keep_idx]
        slices = [slices[i] for i in keep_idx]

    if expected_leads is not None:
        wanted_l = set(expected_leads)
        keep_idx_l = [idx for idx, h in enumerate(leads) if h in wanted_l]
        if not keep_idx_l:
            raise ValueError(f"Imported Pangu NetCDF lead_hours {leads} do not overlap requested {expected_leads}.")
        leads = [leads[idx] for idx in keep_idx_l]
        slices = [s.isel(time=keep_idx_l) for s in slices]

    return init_times, leads, slices


def import_pangu_outputs(
    import_path: Path,
    variant: str,
    datasets_dir: Path,
    expected_inits: Optional[Sequence[dt.datetime]] = None,
    expected_leads: Optional[Sequence[int]] = None,
) -> Tuple[List[dt.datetime], List[int], List[Dict[str, Any]], xr.Dataset, Dict[str, Any], Optional[xr.Dataset], Optional[xr.Dataset], str]:
    nc_files = _find_nc_files(import_path)
    init_times, leads, pred_slices = _standardize_external_nc(
        nc_files, expected_inits=expected_inits, expected_leads=expected_leads
    )

    single_cache: Dict[Path, xr.Dataset] = {}
    press_cache: Dict[Tuple[int, int], xr.Dataset] = {}
    all_rows: List[Dict[str, Any]] = []
    domain_info: Optional[Dict[str, Any]] = None
    last_pred: Optional[xr.Dataset] = None
    last_truth: Optional[xr.Dataset] = None
    last_label = ""
    lead_steps = max(leads) // 6

    for t_init, p_canon in zip(init_times, pred_slices):
        if domain_info is None:
            domain_info = infer_domain_info(p_canon)
        truth_canon = xr.Dataset()
        try:
            _, t_full = load_window_raw(
                datasets_dir,
                single_cache,
                press_cache,
                t_init,
                lead_steps,
                target_deg=None,
                require_tp=False,
            )
            valid_times = p_canon["time"].values
            truth_canon = t_full.sel(time=valid_times)
            if list(truth_canon["lat"].values) != list(p_canon["lat"].values) or list(truth_canon["lon"].values) != list(p_canon["lon"].values):
                truth_canon = truth_canon.interp(lat=p_canon["lat"], lon=p_canon["lon"], method="linear")
        except Exception as exc:
            print(f"[WARN] Could not load ERA5 truth for imported Pangu init {t_init.isoformat()} ({exc}); writing truth_mean=NA.")

        all_rows.extend(
            compute_step_metrics(
                p_canon,
                truth_canon,
                model="pangu",
                variant=variant,
                init_dt=t_init,
                lead_hours_list=leads,
                domain_info=domain_info,
                precip_supported=False,
            )
        )
        last_pred = p_canon.isel(time=-1)
        last_truth = truth_canon.isel(time=-1) if truth_canon.data_vars else None
        last_label = f"{(t_init + dt.timedelta(hours=leads[-1])).strftime('%Y-%m-%d %H:%M')} +{leads[-1]}h"

    forecast_ds = build_forecast_dataset(init_times, leads, pred_slices, precip_supported=False)
    return init_times, leads, all_rows, forecast_ds, (domain_info or {}), last_pred, last_truth, last_label
