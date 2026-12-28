"""FourCastNet backend adapter (Earth2Studio SFNO/FCN with ERA5 GRIB input bridging)."""

from __future__ import annotations

import datetime as dt
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import xarray as xr

SCRIPTS_DIR = Path(__file__).resolve().parent.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import inspect_grib_schema as bridge
from backends.era5_loader import check_era5_files, load_window_raw
from backends.metrics_io import (
    build_forecast_dataset,
    compute_step_metrics,
    extract_canonical_fields,
    infer_domain_info,
)

FCN_VARIANTS = {
    "fcnv2_sm": "Earth2Studio SFNO (73 channels, 13 pressure levels, 0.25 deg)",
    "fcn": "Earth2Studio FourCastNet v1 AFNO (26 channels, 0.25 deg)",
}


def check_required_files(
    variant: str,
    init_times: Sequence[dt.datetime],
    x_days: int,
    datasets_dir: Path,
    cache_root: Path,
) -> List[str]:
    del variant, cache_root
    return check_era5_files(init_times, x_days, datasets_dir)


def _e2_var_to_da(bridged: xr.Dataset, code: str, t_init: dt.datetime) -> xr.DataArray:
    """Map Earth2Studio variable code (e.g. 't2m', 'u10m', 'z500', 'r850') from bridged ERA5."""
    t_ns = np.datetime64(t_init, "ns")
    ds_t = bridged.sel(time=t_ns)

    direct_map = {
        "t2m": "2m_temperature",
        "u10m": "10m_u_component_of_wind",
        "v10m": "10m_v_component_of_wind",
        "u100m": "100m_u_component_of_wind",
        "v100m": "100m_v_component_of_wind",
        "msl": "mean_sea_level_pressure",
        "sp": "surface_pressure",
        "tcwv": "total_column_water_vapour",
    }
    if code in direct_map:
        name = direct_map[code]
        if name in ds_t:
            return ds_t[name]
        # Graceful fallback if u100/v100 wasn't in older GRIBs
        if code == "u100m" and "10m_u_component_of_wind" in ds_t:
            return ds_t["10m_u_component_of_wind"]
        if code == "v100m" and "10m_v_component_of_wind" in ds_t:
            return ds_t["10m_v_component_of_wind"]
        raise KeyError(f"Missing ERA5 surface variable '{name}' required for FourCastNet code '{code}'.")

    prefix_map = {
        "z": "geopotential",
        "t": "temperature",
        "u": "u_component_of_wind",
        "v": "v_component_of_wind",
        "q": "specific_humidity",
        "r": "relative_humidity",
    }
    var_prefix = code[0]
    lvl = int(code[1:])
    long_name = prefix_map.get(var_prefix)
    if long_name is None or long_name not in ds_t:
        raise KeyError(f"Missing ERA5 pressure variable for FourCastNet code '{code}'.")
    return ds_t[long_name].sel(level=lvl)


def _e2_tensor_to_canon(arr: np.ndarray, var_codes: Sequence[str], lats: np.ndarray, lons: np.ndarray, valid_times: np.ndarray) -> xr.Dataset:
    """Convert [lead, var, lat, lon] numpy array back into canonical xarray Dataset."""
    data_vars: Dict[str, Any] = {}
    code_to_idx = {c: i for i, c in enumerate(var_codes)}

    if "t2m" in code_to_idx:
        data_vars["temp_2m_C"] = (("time", "lat", "lon"), arr[:, code_to_idx["t2m"]] - 273.15)
    if "msl" in code_to_idx:
        data_vars["msl_pressure_hPa"] = (("time", "lat", "lon"), arr[:, code_to_idx["msl"]] / 100.0)
    if "z500" in code_to_idx:
        data_vars["geopotential_500hPa_m2s2"] = (("time", "lat", "lon"), arr[:, code_to_idx["z500"]])
    if "u10m" in code_to_idx and "v10m" in code_to_idx:
        data_vars["wind_10m_speed_ms"] = (
            ("time", "lat", "lon"),
            np.hypot(arr[:, code_to_idx["u10m"]], arr[:, code_to_idx["v10m"]]),
        )
    if "t850" in code_to_idx:
        data_vars["temp_850hPa_C"] = (("time", "lat", "lon"), arr[:, code_to_idx["t850"]] - 273.15)
    if "u850" in code_to_idx and "v850" in code_to_idx:
        data_vars["wind_850hPa_speed_ms"] = (
            ("time", "lat", "lon"),
            np.hypot(arr[:, code_to_idx["u850"]], arr[:, code_to_idx["v850"]]),
        )

    ds = xr.Dataset(data_vars, coords={"time": valid_times, "lat": lats, "lon": lons})
    return extract_canonical_fields(ds, precip_supported=False)


def run_fourcastnet(
    variant: str,
    init_times: Sequence[dt.datetime],
    x_days: int,
    datasets_dir: Path,
    cache_root: Path,
    precision: str = "fp16",
    device: str = "auto",
    seed: int = 0,
) -> Tuple[List[Dict[str, Any]], xr.Dataset, Dict[str, Any], Optional[xr.Dataset], Optional[xr.Dataset], str]:
    try:
        import torch
        from earth2studio.models import px as e2_px
    except ImportError as exc:
        raise RuntimeError(
            "FourCastNet runner requires `torch` and `earth2studio` (Python >=3.10). "
            f"Import failed: {exc}. On Python 3.8 HPC, either bundle portable Python 3.11 via "
            "`python scripts/download_setup_bundle.py --python-version 3.11 --with-portable-python` "
            "or run on an Earth2Studio environment."
        ) from exc

    torch.manual_seed(int(seed))
    fcn_dir = cache_root / "fcn_cache"
    fcn_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("EARTH2STUDIO_CACHE", str(fcn_dir.resolve()))

    model_cls = e2_px.SFNO if variant == "fcnv2_sm" else e2_px.FCN
    model = model_cls.load_model(model_cls.load_default_package())

    if device == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device)
    model = model.to(dev)
    if precision == "fp16" and dev.type == "cuda":
        model = model.half()
    model.eval()

    in_coords = model.input_coords()
    var_codes = list(in_coords["variable"])
    model_lats = np.asarray(in_coords["lat"])
    model_lons = np.asarray(in_coords["lon"])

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

    for t_init in init_times:
        print(f"[fourcastnet:{variant}] Init {t_init.strftime('%Y-%m-%d %H:%M')} (+{x_days}d / {lead_steps} steps)")
        bridged, truth_canon = load_window_raw(
            datasets_dir,
            single_cache,
            press_cache,
            t_init,
            lead_steps,
            target_deg=None,
            target_levels=bridge.EXPECTED_PRESSURE_LEVELS_HPA,
            include_optional_vars=True,
            require_tp=False,
        )
        # Reindex truth to model lat/lon (e.g. 720 lats for FCNv1 if needed)
        truth_aligned = truth_canon.interp(lat=model_lats, lon=model_lons, method="linear")
        if domain_info is None:
            domain_info = infer_domain_info(truth_aligned)

        chans = []
        for code in var_codes:
            da = _e2_var_to_da(bridged, code, t_init)
            if list(da["lat"].values) != list(model_lats) or list(da["lon"].values) != list(model_lons):
                da = da.interp(lat=model_lats, lon=model_lons, method="linear")
            chans.append(da.values.astype(np.float32))
        x_np = np.stack(chans, axis=0)[np.newaxis, np.newaxis, ...]  # [batch=1, lead=1, var, lat, lon]
        x_tensor = torch.from_numpy(x_np).to(dev)
        if precision == "fp16" and dev.type == "cuda":
            x_tensor = x_tensor.half()

        coords = {
            "batch": np.array([0]),
            "time": np.array([np.datetime64(t_init, "ns")]),
            "lead_time": in_coords["lead_time"],
            "variable": np.array(var_codes),
            "lat": model_lats,
            "lon": model_lons,
        }

        step_arrays = []
        with torch.no_grad():
            iterator = model.create_iterator(x_tensor, coords)
            for step_idx, (pred_x, _) in enumerate(iterator):
                if step_idx == 0:
                    continue  # step 0 is initial condition
                step_arrays.append(pred_x[0, 0].detach().float().cpu().numpy())
                if step_idx >= lead_steps:
                    break

        pred_np = np.stack(step_arrays, axis=0)
        valid_times = np.array(
            [np.datetime64(t_init + dt.timedelta(hours=h), "ns") for h in lead_hours_list],
            dtype="datetime64[ns]",
        )
        p_canon = _e2_tensor_to_canon(pred_np, var_codes, model_lats, model_lons, valid_times)
        pred_slices.append(p_canon)
        all_rows.extend(
            compute_step_metrics(
                p_canon,
                truth_aligned,
                model="fourcastnet",
                variant=variant,
                init_dt=t_init,
                lead_hours_list=lead_hours_list,
                domain_info=domain_info,
                precip_supported=False,
            )
        )
        last_pred = p_canon.isel(time=-1)
        last_truth = truth_aligned.isel(time=-1)
        last_label = f"{(t_init + dt.timedelta(days=x_days)).strftime('%Y-%m-%d %H:%M')} +{x_days}d"

    forecast_ds = build_forecast_dataset(init_times, lead_hours_list, pred_slices, precip_supported=False)
    return all_rows, forecast_ds, (domain_info or {}), last_pred, last_truth, last_label
