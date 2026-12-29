"""Shared global ERA5 GRIB window loading and init-schedule utilities."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import xarray as xr

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from common.download_common import is_nonempty, resolve_single_grib
import common.grib_normalizer as bridge
from common.metrics_io import extract_canonical_fields


def parse_ddmmyy_range(range_str: str) -> Tuple[dt.datetime, dt.datetime]:
    """Parse `ddmmyy-ddmmyy` into (start_dt, end_dt) at 00:00 UTC."""
    parts = range_str.strip().split("-")
    if len(parts) != 2 or any(len(p) != 6 or not p.isdigit() for p in parts):
        raise ValueError(f"Invalid range '{range_str}'. Expected ddmmyy-ddmmyy (e.g. 010124-310124).")
    start = dt.datetime.strptime(parts[0], "%d%m%y")
    end = dt.datetime.strptime(parts[1], "%d%m%y")
    if end <= start:
        raise ValueError(f"End date ({end.date()}) must be strictly after start date ({start.date()}).")
    return start, end


def build_init_schedule(
    start_dt: dt.datetime,
    end_dt: dt.datetime,
    x_days: int,
    stride_days: int,
    init_hour: str = "00",
) -> List[dt.datetime]:
    """Build initialization timestamps between start_dt+x_days and end_dt."""
    hours = [0, 6, 12, 18] if init_hour == "all" else [int(init_hour)]
    inits: List[dt.datetime] = []
    cur_day = start_dt + dt.timedelta(days=x_days)
    while cur_day <= end_dt:
        for h in hours:
            t = cur_day.replace(hour=h, minute=0, second=0, microsecond=0)
            if t <= end_dt.replace(hour=23, minute=59):
                inits.append(t)
        cur_day += dt.timedelta(days=stride_days)
    return inits


def months_in_span(start_dt: dt.datetime, end_dt: dt.datetime) -> List[Tuple[int, int]]:
    months: List[Tuple[int, int]] = []
    cur = dt.datetime(start_dt.year, start_dt.month, 1)
    stop = dt.datetime(end_dt.year, end_dt.month, 1)
    while cur <= stop:
        months.append((cur.year, cur.month))
        cur = dt.datetime(cur.year + 1, 1, 1) if cur.month == 12 else dt.datetime(cur.year, cur.month + 1, 1)
    return months


def check_era5_files(
    init_times: Sequence[dt.datetime],
    x_days: int,
    datasets_dir: Path,
) -> List[str]:
    """Return missing single-level or pressure-level GRIB paths needed for `init_times` + `x_days` truth."""
    if not init_times:
        return ["No initialization timestamps generated for the requested range/days/stride."]
    span_start = min(init_times) - dt.timedelta(hours=12)
    span_end = max(init_times) + dt.timedelta(days=x_days)
    missing: List[str] = []
    for y, m in months_in_span(span_start, span_end):
        sp = resolve_single_grib(datasets_dir, y, m)
        if not is_nonempty(sp):
            missing.append(str(sp))
        pp = datasets_dir / "pressure_levels" / str(y) / f"era5_pressure_{y}_{m:02d}.grib"
        if not is_nonempty(pp):
            missing.append(str(pp))
    return missing


def load_window_raw(
    datasets_dir: Path,
    single_cache: Dict[Path, xr.Dataset],
    press_cache: Dict[Tuple[int, int], xr.Dataset],
    t_init: dt.datetime,
    lead_steps: int,
    target_deg: Optional[float] = None,
    target_levels: Optional[Sequence[int]] = None,
    include_optional_vars: bool = False,
    require_tp: bool = True,
) -> Tuple[xr.Dataset, xr.Dataset]:
    """Load [t_init-6h, t_init, ...lead_steps] bridged dataset and canonical truth slice."""
    t_first = t_init - dt.timedelta(hours=12)
    t_last = t_init + dt.timedelta(hours=6 * lead_steps)
    months = months_in_span(t_first, t_last)

    single_paths: List[Path] = []
    for y, m in months:
        sp = resolve_single_grib(datasets_dir, y, m)
        if sp not in single_paths:
            single_paths.append(sp)
        if sp not in single_cache:
            single_cache[sp] = bridge.open_grib_no_idx(sp)

    for ym in months:
        if ym not in press_cache:
            y, m = ym
            press_cache[ym] = bridge.open_grib_no_idx(
                datasets_dir / "pressure_levels" / str(y) / f"era5_pressure_{y}_{m:02d}.grib"
            )

    ds_s = (
        single_cache[single_paths[0]]
        if len(single_paths) == 1
        else xr.concat([single_cache[p] for p in single_paths], dim="time")
    )
    ds_p = (
        press_cache[months[0]]
        if len(months) == 1
        else xr.concat([press_cache[ym] for ym in months], dim="time")
    )

    t_s = np.datetime64(t_first, "ns")
    t_e = np.datetime64(t_last, "ns")
    ds_s_win = ds_s.sel(time=slice(t_s, t_e))
    ds_p_win = ds_p.sel(time=slice(t_s, t_e))

    bridged, report = bridge.validate_and_bridge(
        ds_s_win,
        ds_p_win,
        init_time=np.datetime64(t_init, "ns"),
        lead_steps=lead_steps,
        target_resolution_deg=target_deg,
        target_levels=target_levels,
        include_optional_vars=include_optional_vars,
        require_tp=require_tp,
    )
    if not report.ok or bridged is None:
        raise RuntimeError(f"GRIB validation failed at {t_init.isoformat()}: {report.errors}")

    # Truth slices are steps [2:] (after [-6h, 0h] inputs)
    truth_raw = bridged.isel(time=slice(2, None))
    truth_canon = extract_canonical_fields(truth_raw, precip_supported=require_tp)
    return bridged, truth_canon
