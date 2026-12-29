"""GRIB-to-canonical schema inspection, coordinate normalization, and GraphCast bridge.

Handles:
  - cfgrib multi-hypercube merging along `valid_time` (coord) -> `time` (dim)
  - `Dataset.sizes` (avoiding deprecated `.dims` dict sizing)
  - `t2m` -> `2m_temperature`, `u100`/`100u` -> `100m_u_component_of_wind`, `v100`/`100v` -> `100m_v_component_of_wind`
  - Ascending latitude (`-90..90`), `0..360` longitude, ascending pressure levels (`50..1000` or 37L)
  - 6-hour precipitation accumulation (`tp`) over `[t-5h .. t]`
  - `float32` vs `bfloat16` precision metadata awareness
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Iterable

import numpy as np
import xarray as xr

EXPECTED_PRESSURE_LEVELS_HPA = (
    50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000,
)
EXPECTED_PRESSURE_LEVELS_37_HPA = (
    1, 2, 3, 5, 7, 10, 20, 30, 50, 70, 100, 125, 150, 175, 200, 225, 250, 300,
    350, 400, 450, 500, 550, 600, 650, 700, 750, 775, 800, 825, 850, 875, 900,
    925, 950, 975, 1000,
)

# cfgrib shortName -> canonical variable name
SINGLE_VAR_MAP = {
    "t2m": "2m_temperature",
    "u10": "10m_u_component_of_wind",
    "v10": "10m_v_component_of_wind",
    "msl": "mean_sea_level_pressure",
    "tp": "total_precipitation_6hr",
}

OPTIONAL_SINGLE_VAR_MAP = {
    "d2m": "2m_dewpoint_temperature",
    "sp": "surface_pressure",
    "sst": "sea_surface_temperature",
    "u100": "100m_u_component_of_wind",
    "100u": "100m_u_component_of_wind",
    "v100": "100m_v_component_of_wind",
    "100v": "100m_v_component_of_wind",
    "tcwv": "total_column_water_vapour",
}

PRESSURE_VAR_MAP = {
    "z": "geopotential",
    "q": "specific_humidity",
    "t": "temperature",
    "u": "u_component_of_wind",
    "v": "v_component_of_wind",
    "w": "vertical_velocity",
}

OPTIONAL_PRESSURE_VAR_MAP = {
    "r": "relative_humidity",
}

STATIC_AND_FORCING_VARS = (
    "geopotential_at_surface",
    "land_sea_mask",
    "toa_incident_solar_radiation",
)


@dataclass
class ValidationReport:
    ok: bool
    errors: list[str]
    warnings: list[str]
    summary: dict[str, object]


def open_grib_no_idx(path: Path) -> xr.Dataset:
    """Open a GRIB file with cfgrib without writing .idx sidecar files.

    CDS ERA5 single-level GRIBs mix instantaneous fields (step=0) with accumulated
    `tp` (step>0), which cfgrib splits into multiple hypercubes; merge them along
    `valid_time` -> `time` so `tp` and `t2m`/`u100`/`v100` are always preserved.
    """
    import cfgrib

    dss = cfgrib.open_datasets(str(path), backend_kwargs={"indexpath": ""})
    if len(dss) == 1:
        ds0 = dss[0]
        if "time" not in ds0.dims and "valid_time" in ds0.coords and "valid_time" in ds0.dims:
            ds0 = ds0.rename({"valid_time": "time"})
        return ds0

    parts: list[xr.Dataset] = []
    drop_scalar = ("step", "valid_time", "number", "surface", "meanSea", "heightAboveGround", "entireAtmosphere")
    for ds in dss:
        if "step" in ds.dims and "valid_time" in ds.coords:
            ds = ds.stack(_vt=("time", "step")).reset_index("_vt", drop=True)
            vt = ds["valid_time"].values
            ds = ds.drop_vars([c for c in ("time",) + drop_scalar if c in ds.coords])
            ds = ds.assign_coords(_vt=vt).rename({"_vt": "time"})
            ds = ds.sel(time=~np.isnat(ds["time"].values)).sortby("time").transpose("time", ...)
        elif "valid_time" in ds.coords and "time" not in ds.dims:
            vt = ds["valid_time"].values
            ds = ds.drop_vars([c for c in ("time",) + drop_scalar if c in ds.coords])
            if "valid_time" in ds.dims:
                ds = ds.rename({"valid_time": "time"})
            else:
                ds = ds.assign_coords(time=vt)
        else:
            ds = ds.drop_vars([c for c in drop_scalar if c in ds.coords])
        parts.append(ds)
    return xr.merge(parts, compat="override", join="outer")


def normalize_coords(ds: xr.Dataset) -> xr.Dataset:
    """Normalize lat (-90..90 ascending), lon (0..360), level (ascending), and time."""
    rename = {}
    if "latitude" in ds.coords and "lat" not in ds.coords:
        rename["latitude"] = "lat"
    if "longitude" in ds.coords and "lon" not in ds.coords:
        rename["longitude"] = "lon"
    if "isobaricInhPa" in ds.coords and "level" not in ds.coords:
        rename["isobaricInhPa"] = "level"
    if "valid_time" in ds.dims and "time" not in ds.dims:
        rename["valid_time"] = "time"
    if rename:
        ds = ds.rename(rename)

    # GraphCast expects ascending lat (-90..90), lon (0..360), and level (50..1000)
    if "lat" in ds.coords and ds["lat"].size > 1 and float(ds["lat"].values[0]) > float(ds["lat"].values[-1]):
        ds = ds.sortby("lat")
    if "lon" in ds.coords:
        lon = ds["lon"].values
        if np.any(lon < 0):
            ds = ds.assign_coords(lon=(ds["lon"] % 360.0)).sortby("lon")
        elif ds["lon"].size > 1 and float(lon[0]) > float(lon[-1]):
            ds = ds.sortby("lon")
    if "level" in ds.coords and ds["level"].size > 1 and float(ds["level"].values[0]) > float(ds["level"].values[-1]):
        ds = ds.sortby("level")
    if "time" in ds.coords and ds["time"].size > 1:
        ds = ds.sortby("time")
    return ds


# Backwards-compatible internal alias
_normalize_coords = normalize_coords


def compute_tp_6hr(tp_hourly: xr.DataArray, target_times: Iterable[np.datetime64]) -> xr.DataArray:
    """Sum hourly ERA5 `tp` (m) over the 6-hour window (t-5h .. t] for each target time."""
    slices = []
    available = set(tp_hourly["time"].values.astype("datetime64[h]"))
    for t in target_times:
        t_h = np.datetime64(t, "h")
        window = [t_h - np.timedelta64(offset, "h") for offset in range(5, -1, -1)]
        missing = [str(w) for w in window if w not in available]
        if missing:
            raise ValueError(
                f"Cannot compute 6h precipitation at {t_h}; missing hourly steps: {missing}"
            )
        acc = tp_hourly.sel(time=[np.datetime64(w, "ns") for w in window]).sum(dim="time")
        acc = acc.expand_dims(time=[np.datetime64(t, "ns")])
        slices.append(acc)
    out = xr.concat(slices, dim="time")
    out.name = "total_precipitation_6hr"
    out.attrs["units"] = "m"
    return out


def validate_and_bridge(
    ds_single: xr.Dataset,
    ds_pressure: xr.Dataset,
    init_time: np.datetime64 | None = None,
    target_resolution_deg: float | None = None,
    lead_steps: int = 0,
    target_levels: Iterable[int] | None = None,
    include_optional_vars: bool = False,
    require_tp: bool = True,
) -> tuple[xr.Dataset | None, ValidationReport]:
    """Validate ERA5 single + pressure datasets and build a GraphCast-aligned global slice."""
    errors: list[str] = []
    warnings: list[str] = []

    ds_s = normalize_coords(ds_single)
    ds_p = normalize_coords(ds_pressure)

    # 1. Check required variables
    for short_name in SINGLE_VAR_MAP:
        if short_name == "tp" and not require_tp:
            continue
        if short_name not in ds_s.data_vars:
            errors.append(f"Missing single-level variable: {short_name}")
    for short_name in PRESSURE_VAR_MAP:
        if short_name not in ds_p.data_vars:
            errors.append(f"Missing pressure-level variable: {short_name}")

    # 2. Check pressure levels (supports 13-level or 37-level datasets; subsets 37 -> 13 if requested)
    if "level" not in ds_p.coords:
        errors.append("Missing pressure coordinate ('level' / 'isobaricInhPa').")
    else:
        levels = tuple(int(round(v)) for v in ds_p["level"].values)
        if target_levels is not None:
            wanted = tuple(int(v) for v in target_levels)
            if not set(wanted).issubset(levels):
                errors.append(f"Pressure levels mismatch: got {levels}, expected {wanted}")
            elif levels != wanted:
                ds_p = ds_p.sel(level=list(wanted))
        elif levels not in (EXPECTED_PRESSURE_LEVELS_HPA, EXPECTED_PRESSURE_LEVELS_37_HPA):
            errors.append(
                f"Pressure levels mismatch: got {levels}, expected {EXPECTED_PRESSURE_LEVELS_HPA} or 37-level ERA5"
            )

    # 3. Check 6-hour lookback alignment: need [t - 6h, t] plus hourly tp for (t-11h..t]
    if "time" not in ds_s.coords or "time" not in ds_p.coords:
        errors.append("Missing 'time' coordinate.")
        return None, ValidationReport(False, errors, warnings, {})

    common_times = np.intersect1d(ds_s["time"].values, ds_p["time"].values)
    if common_times.size == 0:
        errors.append("No overlapping timestamps between single-level and pressure-level files.")
        return None, ValidationReport(False, errors, warnings, {})

    t_curr = np.datetime64(common_times[-1], "ns") if init_time is None else np.datetime64(init_time, "ns")
    t_prev = t_curr - np.timedelta64(6, "h")
    required_times = [t_prev, t_curr] + [
        t_curr + np.timedelta64(6 * step, "h") for step in range(1, lead_steps + 1)
    ]
    missing_times = [str(np.datetime64(t, "m")) for t in required_times if t not in common_times]
    if missing_times:
        errors.append(f"Missing required 6h timesteps {missing_times} for init_time {t_curr}.")

    # 4. NaN / Inf checks on the required timesteps
    if not errors:
        for name in SINGLE_VAR_MAP:
            if name not in ds_s.data_vars:
                continue
            arr = ds_s[name].sel(time=required_times).values
            if not np.all(np.isfinite(arr)):
                errors.append(f"Non-finite values (NaN/Inf) in single-level '{name}'.")
        for name in PRESSURE_VAR_MAP:
            arr = ds_p[name].sel(time=required_times).values
            if not np.all(np.isfinite(arr)):
                errors.append(f"Non-finite values (NaN/Inf) in pressure-level '{name}'.")

    if errors:
        return None, ValidationReport(False, errors, warnings, {})

    # 5. Build GraphCast-aligned dataset with [t-6h, t, ...lead_steps]
    out_vars: dict[str, xr.DataArray] = {}
    for short_name, gc_name in SINGLE_VAR_MAP.items():
        if short_name not in ds_s.data_vars:
            continue
        if short_name == "tp":
            try:
                out_vars[gc_name] = compute_tp_6hr(ds_s["tp"], required_times)
            except ValueError as exc:
                warnings.append(
                    f"{exc} Falling back to 1-step tp (OK for smoke check, not production)."
                )
                out_vars[gc_name] = ds_s["tp"].sel(time=required_times).rename(gc_name)
        else:
            out_vars[gc_name] = ds_s[short_name].sel(time=required_times).rename(gc_name)

    if include_optional_vars:
        for short_name, gc_name in OPTIONAL_SINGLE_VAR_MAP.items():
            if short_name in ds_s.data_vars:
                out_vars[gc_name] = ds_s[short_name].sel(time=required_times).rename(gc_name)

    for short_name, gc_name in PRESSURE_VAR_MAP.items():
        out_vars[gc_name] = ds_p[short_name].sel(time=required_times).rename(gc_name)

    if include_optional_vars:
        for short_name, gc_name in OPTIONAL_PRESSURE_VAR_MAP.items():
            if short_name in ds_p.data_vars:
                out_vars[gc_name] = ds_p[short_name].sel(time=required_times).rename(gc_name)

    bridged = xr.Dataset(out_vars)
    extra_coords = [c for c in bridged.coords if c not in ("time", "lat", "lon", "level")]
    if extra_coords:
        bridged = bridged.drop_vars(extra_coords)

    # Ensure float32 storage for consistent GraphCast/FourCastNet/Pangu ingestion
    for v in bridged.data_vars:
        if bridged[v].dtype != np.float32:
            bridged[v] = bridged[v].astype(np.float32)

    # Optional global downsample (e.g., 0.25 deg -> 1.0 deg for GraphCast_small)
    if target_resolution_deg is not None:
        new_lat = np.arange(-90.0, 90.0 + 1e-9, target_resolution_deg)
        new_lon = np.arange(0.0, 360.0 - 1e-9, target_resolution_deg)
        bridged = bridged.interp(lat=new_lat, lon=new_lon, method="linear")

    warnings.append(
        "Static/forcing fields not in raw ERA5 GRIBs (attached before model forward): "
        + ", ".join(STATIC_AND_FORCING_VARS)
    )

    summary = {
        "init_time": str(np.datetime64(t_curr, "m")),
        "lookback_time": str(np.datetime64(t_prev, "m")),
        "lat_shape": int(bridged.sizes["lat"]),
        "lon_shape": int(bridged.sizes["lon"]),
        "level_shape": int(bridged.sizes["level"]),
        "dtype": "float32",
        "variables": list(bridged.data_vars),
    }
    return bridged, ValidationReport(True, errors, warnings, summary)


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect and validate global ERA5 GRIBs against canonical schema.")
    parser.add_argument("--single", type=Path, required=True, help="Path to single-level .grib")
    parser.add_argument("--pressure", type=Path, required=True, help="Path to pressure-level .grib")
    parser.add_argument("--init-time", type=str, default=None, help="ISO timestamp for t (default: latest common)")
    parser.add_argument("--target-deg", type=float, default=None, help="Optional global regrid resolution (e.g. 1.0)")
    parser.add_argument("--levels", type=int, choices=[13, 37], default=None, help="Optional pressure-level subset (13 or 37)")
    parser.add_argument("--include-optional", action="store_true", help="Include optional vars such as u100/v100/tcwv/r")
    parser.add_argument("--out-nc", type=Path, default=None, help="Optional output NetCDF path")
    args = parser.parse_args()

    ds_s = open_grib_no_idx(args.single)
    ds_p = open_grib_no_idx(args.pressure)
    init_t = np.datetime64(args.init_time, "ns") if args.init_time else None
    target_levels = (
        EXPECTED_PRESSURE_LEVELS_HPA
        if args.levels == 13
        else (EXPECTED_PRESSURE_LEVELS_37_HPA if args.levels == 37 else None)
    )

    bridged, report = validate_and_bridge(
        ds_s,
        ds_p,
        init_time=init_t,
        target_resolution_deg=args.target_deg,
        target_levels=target_levels,
        include_optional_vars=args.include_optional,
    )
    for w in report.warnings:
        print(f"[WARN] {w}")
    if not report.ok or bridged is None:
        for e in report.errors:
            print(f"[FAIL] {e}", file=sys.stderr)
        return 1

    print("[PASS] Schema validation succeeded:", report.summary)
    if args.out_nc is not None:
        args.out_nc.parent.mkdir(parents=True, exist_ok=True)
        bridged.to_netcdf(args.out_nc)
        print(f"[SAVED] {args.out_nc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
