"""Pangu-Weather backend adapter (ONNX Runtime with memory-arena guards)."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import xarray as xr

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from common.download_common import is_nonempty
import common.grib_normalizer as bridge
from common.era5_loader import check_era5_files, load_window_raw
from common.metrics_io import (
    build_forecast_dataset,
    compute_step_metrics,
    extract_canonical_fields,
    infer_domain_info,
)

# Pangu-Weather canonical ONNX level & variable order (13 levels: 1000 -> 50 hPa, descending lat 90 -> -90)
PANGU_LEVELS_DESC = [1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 50]
PANGU_UPPER_VARS = ("geopotential", "specific_humidity", "temperature", "u_component_of_wind", "v_component_of_wind")
PANGU_SURFACE_VARS = ("mean_sea_level_pressure", "10m_u_component_of_wind", "10m_v_component_of_wind", "2m_temperature")


def _resolve_pangu_onnx(pangu_dir: Path, filename: str) -> Path:
    direct = pangu_dir / filename
    if is_nonempty(direct):
        return direct
    if pangu_dir.exists():
        for found in sorted(pangu_dir.rglob(filename)):
            if is_nonempty(found):
                return found
    return direct


def check_required_files(
    variant: str,
    init_times: Sequence[dt.datetime],
    x_days: int,
    datasets_dir: Path,
    cache_root: Path,
) -> List[str]:
    pangu_dir = cache_root / "pangu_cache"
    missing: List[str] = []
    if variant in ("pangu24", "pangu24_6"):
        p24 = _resolve_pangu_onnx(pangu_dir, "pangu_weather_24.onnx")
        if not is_nonempty(p24):
            missing.append(str(p24))
    if variant in ("pangu6", "pangu24_6"):
        p6 = _resolve_pangu_onnx(pangu_dir, "pangu_weather_6.onnx")
        if not is_nonempty(p6):
            missing.append(str(p6))
    missing.extend(check_era5_files(init_times, x_days, datasets_dir))
    return missing


def _load_onnx_session(onnx_path: Path, device: str):
    import onnxruntime as ort

    # Disable ONNX arena/pattern/reuse to prevent host RAM ballooning across rollout steps
    opts = ort.SessionOptions()
    opts.enable_cpu_mem_arena = False
    opts.enable_mem_pattern = False
    opts.enable_mem_reuse = False
    available = ort.get_available_providers()
    if device == "cpu":
        providers = ["CPUExecutionProvider"]
    elif "CUDAExecutionProvider" in available:
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    else:
        providers = ["CPUExecutionProvider"]
    return ort.InferenceSession(str(onnx_path), sess_options=opts, providers=providers)


def _bridged_to_pangu_arrays(bridged: xr.Dataset, t_init: dt.datetime) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract Pangu-ordered (5, 13, 721, 1440) upper & (4, 721, 1440) surface arrays (lat 90 -> -90)."""
    ds_t = bridged.sel(time=np.datetime64(t_init, "ns")).sortby("lat", ascending=False)
    ds_t = ds_t.sel(level=PANGU_LEVELS_DESC)

    upper = np.stack([ds_t[v].values.astype(np.float32) for v in PANGU_UPPER_VARS], axis=0)
    surf = np.stack([ds_t[v].values.astype(np.float32) for v in PANGU_SURFACE_VARS], axis=0)
    lats_desc = ds_t["lat"].values
    lons = ds_t["lon"].values
    return upper, surf, lats_desc, lons


def _pangu_outputs_to_canon(
    upper_steps: List[np.ndarray],
    surf_steps: List[np.ndarray],
    lats_desc: np.ndarray,
    lons: np.ndarray,
    valid_times: np.ndarray,
) -> xr.Dataset:
    u_arr = np.stack(upper_steps, axis=0)
    s_arr = np.stack(surf_steps, axis=0)
    idx_500 = PANGU_LEVELS_DESC.index(500)
    idx_850 = PANGU_LEVELS_DESC.index(850)

    ds = xr.Dataset(
        {
            "temp_2m_C": (("time", "lat", "lon"), s_arr[:, 3] - 273.15),
            "msl_pressure_hPa": (("time", "lat", "lon"), s_arr[:, 0] / 100.0),
            "geopotential_500hPa_m2s2": (("time", "lat", "lon"), u_arr[:, 0, idx_500]),
            "wind_10m_speed_ms": (("time", "lat", "lon"), np.hypot(s_arr[:, 1], s_arr[:, 2])),
            "temp_850hPa_C": (("time", "lat", "lon"), u_arr[:, 2, idx_850] - 273.15),
            "wind_850hPa_speed_ms": (
                ("time", "lat", "lon"),
                np.hypot(u_arr[:, 3, idx_850], u_arr[:, 4, idx_850]),
            ),
        },
        coords={"time": valid_times, "lat": lats_desc, "lon": lons},
    ).sortby("lat")
    return extract_canonical_fields(ds, precip_supported=False)


def run_pangu(
    variant: str,
    init_times: Sequence[dt.datetime],
    x_days: int,
    datasets_dir: Path,
    cache_root: Path,
    device: str = "auto",
) -> Tuple[List[Dict[str, Any]], xr.Dataset, Dict[str, Any], Optional[xr.Dataset], Optional[xr.Dataset], str]:
    pangu_dir = cache_root / "pangu_cache"
    sess_24 = _load_onnx_session(_resolve_pangu_onnx(pangu_dir, "pangu_weather_24.onnx"), device) if variant in ("pangu24", "pangu24_6") else None
    sess_6 = _load_onnx_session(_resolve_pangu_onnx(pangu_dir, "pangu_weather_6.onnx"), device) if variant in ("pangu6", "pangu24_6") else None

    lead_steps = x_days * 4
    lead_hours_list = [(i + 1) * 6 for i in range(lead_steps)]
    single_cache: Dict[Path, xr.Dataset] = {}
    press_cache: Dict[Tuple[int, int], xr.Dataset] = {}

    all_rows: List[Dict[str, Any]] = []
    pred_slices: List[xr.Dataset] = []
    domain_info: Optional[Dict[str, Any]] = None
    last_pred: Optional[xr.Dataset] = None
    last_truth: Optional[xr.Dataset] = None
    last_label = ""
    active_leads: List[int] = []

    for t_init in init_times:
        print(f"[pangu:{variant}] Init {t_init.strftime('%Y-%m-%d %H:%M')} (+{x_days}d / {lead_steps} steps)")
        bridged, truth_canon = load_window_raw(
            datasets_dir,
            single_cache,
            press_cache,
            t_init,
            lead_steps,
            target_deg=None,
            target_levels=bridge.EXPECTED_PRESSURE_LEVELS_HPA,
            require_tp=False,
        )
        if domain_info is None:
            domain_info = infer_domain_info(truth_canon)

        base_upper, base_surf, lats_desc, lons = _bridged_to_pangu_arrays(bridged, t_init)
        cur24_u, cur24_s = base_upper.copy(), base_surf.copy()
        cur_u, cur_s = base_upper.copy(), base_surf.copy()
        upper_steps: List[np.ndarray] = []
        surf_steps: List[np.ndarray] = []
        active_leads = []

        for step in range(1, lead_steps + 1):
            lead_h = step * 6
            if variant == "pangu24":
                if lead_h % 24 != 0:
                    continue
                cur24_u, cur24_s = sess_24.run(None, {"input": cur24_u, "input_surface": cur24_s})
                upper_steps.append(cur24_u)
                surf_steps.append(cur24_s)
                active_leads.append(lead_h)
            elif variant == "pangu6":
                cur_u, cur_s = sess_6.run(None, {"input": cur_u, "input_surface": cur_s})
                upper_steps.append(cur_u)
                surf_steps.append(cur_s)
                active_leads.append(lead_h)
            else:
                if lead_h % 24 == 0:
                    cur24_u, cur24_s = sess_24.run(None, {"input": cur24_u, "input_surface": cur24_s})
                    cur_u, cur_s = cur24_u, cur24_s
                else:
                    cur_u, cur_s = sess_6.run(None, {"input": cur_u, "input_surface": cur_s})
                upper_steps.append(cur_u)
                surf_steps.append(cur_s)
                active_leads.append(lead_h)

        valid_times = np.array(
            [np.datetime64(t_init + dt.timedelta(hours=h), "ns") for h in active_leads],
            dtype="datetime64[ns]",
        )
        p_canon = _pangu_outputs_to_canon(upper_steps, surf_steps, lats_desc, lons, valid_times)
        t_aligned = truth_canon.sel(time=valid_times)
        pred_slices.append(p_canon)
        all_rows.extend(
            compute_step_metrics(
                p_canon,
                t_aligned,
                model="pangu",
                variant=variant,
                init_dt=t_init,
                lead_hours_list=active_leads,
                domain_info=domain_info,
                precip_supported=False,
            )
        )
        last_pred = p_canon.isel(time=-1)
        last_truth = t_aligned.isel(time=-1)
        last_label = f"{(t_init + dt.timedelta(days=x_days)).strftime('%Y-%m-%d %H:%M')} +{x_days}d"

    forecast_ds = build_forecast_dataset(init_times, active_leads, pred_slices, precip_supported=False)
    return all_rows, forecast_ds, (domain_info or {}), last_pred, last_truth, last_label
