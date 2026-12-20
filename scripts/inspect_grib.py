"""Inspect a GRIB file and emit a non-sensitive schema and GraphCast gap report."""

from __future__ import annotations

import argparse
import importlib.metadata as importlib_metadata
import json
from pathlib import Path
from typing import Any

import cfgrib
import eccodes
import numpy as np
import xarray as xr
import yaml


def load_config(config_path: Path) -> dict[str, Any]:
    """Load YAML configuration from disk."""
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def check_runtime_packages() -> dict[str, str | None]:
    """Return installed versions of key data and GraphCast packages."""
    installed = {d.metadata["Name"].lower(): d.version for d in importlib_metadata.distributions()}
    targets = ["xarray", "cfgrib", "eccodes", "netcdf4", "numpy", "pandas", "pyyaml", "jax", "jaxlib", "dm-haiku", "graphcast"]
    return {pkg: installed.get(pkg) for pkg in targets}


def analyze_grib(grib_path: Path, contract: dict[str, Any]) -> dict[str, Any]:
    """Inspect GRIB datasets via cfgrib/eccodes and compute base GraphCast gaps."""
    datasets = cfgrib.open_datasets(str(grib_path))
    if not datasets:
        raise ValueError(f"No datasets decoded from GRIB file: {grib_path}")

    ds: xr.Dataset = datasets[0]
    lats = ds["latitude"].values
    lons = ds["longitude"].values
    times = ds["time"].values

    lat_min, lat_max = float(np.min(lats)), float(np.max(lats))
    lon_min, lon_max = float(np.min(lons)), float(np.max(lons))
    lat_step = float(lats[1] - lats[0]) if len(lats) > 1 else None
    lon_step = float(lons[1] - lons[0]) if len(lons) > 1 else None

    time_steps_hours: list[int] = []
    if len(times) > 1:
        diffs = np.unique(np.diff(times).astype("timedelta64[h]"))
        time_steps_hours = [int(d / np.timedelta64(1, "h")) for d in diffs]

    present_vars: dict[str, dict[str, Any]] = {}
    for var_name in ds.data_vars:
        da = ds[var_name]
        present_vars[var_name] = {
            "dims": list(da.dims),
            "shape": list(da.shape),
            "dtype": str(da.dtype),
            "long_name": da.attrs.get("long_name"),
            "units": da.attrs.get("units"),
            "grib_short_name": da.attrs.get("GRIB_shortName"),
        }

    blockers: list[str] = []
    if (lat_max - lat_min) < 170.0 or (lon_max - lon_min) < contract.get("expected_global_lon_span_deg", 359.0):
        blockers.append(
            f"Regional spatial coverage only (lat {lat_min}..{lat_max}, lon {lon_min}..{lon_max}); "
            "base GraphCast requires global coverage."
        )

    if "isobaricInhPa" not in ds.coords and "level" not in ds.coords:
        blockers.append("No pressure-level vertical coordinate (isobaricInhPa/level) present.")

    missing_surface = [v for v in contract.get("required_surface_vars", []) if v not in present_vars]
    if missing_surface:
        blockers.append(f"Missing required surface variables: {missing_surface} (present: {list(present_vars.keys())}).")

    missing_pressure = list(contract.get("required_pressure_vars", []))
    blockers.append(f"Missing required pressure-level variables: {missing_pressure}.")

    missing_static = list(contract.get("required_static_or_forcing_vars", []))
    blockers.append(f"Missing required static/forcing variables: {missing_static}.")

    pkgs = check_runtime_packages()
    missing_pkgs = [p for p in ("jax", "jaxlib", "dm-haiku", "graphcast") if pkgs.get(p) is None]
    if missing_pkgs:
        blockers.append(f"Missing local GraphCast runtime packages: {missing_pkgs}.")

    return {
        "grib_path": str(grib_path),
        "file_size_bytes": grib_path.stat().st_size,
        "eccodes_api_version": eccodes.codes_get_api_version(),
        "num_cfgrib_datasets": len(datasets),
        "dims": {k: int(v) for k, v in ds.sizes.items()},
        "time_range": {
            "start": str(np.datetime_as_string(times[0], unit="s")),
            "end": str(np.datetime_as_string(times[-1], unit="s")),
            "step_hours": time_steps_hours,
        },
        "spatial_bounds": {
            "lat_min": lat_min,
            "lat_max": lat_max,
            "lat_step": lat_step,
            "lon_min": lon_min,
            "lon_max": lon_max,
            "lon_step": lon_step,
        },
        "grib_attrs": {
            "GRIB_edition": ds.attrs.get("GRIB_edition"),
            "GRIB_centre": ds.attrs.get("GRIB_centre"),
            "Conventions": ds.attrs.get("Conventions"),
        },
        "variables": present_vars,
        "runtime_packages": pkgs,
        "base_graphcast_ready": len(blockers) == 0,
        "blockers": blockers,
    }


def format_markdown_report(summary: dict[str, Any]) -> str:
    """Format inspection summary as a concise Markdown gap report."""
    lines = [
        "# GRIB Inspection & Base GraphCast Gap Report",
        "",
        f"- **GRIB File**: `{summary['grib_path']}` ({summary['file_size_bytes']:,} bytes)",
        f"- **ecCodes API**: `{summary['eccodes_api_version']}`",
        f"- **Time Range**: `{summary['time_range']['start']}` to `{summary['time_range']['end']}` "
        f"(step hours: `{summary['time_range']['step_hours']}`, count: `{summary['dims'].get('time')}`)",
        f"- **Spatial Bounds**: lat `{summary['spatial_bounds']['lat_min']}..{summary['spatial_bounds']['lat_max']}` "
        f"(step `{summary['spatial_bounds']['lat_step']}`), lon `{summary['spatial_bounds']['lon_min']}..{summary['spatial_bounds']['lon_max']}` "
        f"(step `{summary['spatial_bounds']['lon_step']}`)",
        f"- **Present Variables**: `{', '.join(summary['variables'].keys())}`",
        f"- **Base GraphCast Ready**: `{summary['base_graphcast_ready']}`",
        "",
        "## Blockers Preventing Base GraphCast Run on This Dataset",
        "",
    ]
    for idx, blocker in enumerate(summary["blockers"], start=1):
        lines.append(f"{idx}. {blocker}")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect GRIB metadata and report base GraphCast schema gaps.")
    parser.add_argument("--config", type=Path, default=Path("configs/onboarding.yaml"), help="Path to onboarding YAML.")
    parser.add_argument("--grib", type=Path, default=None, help="Override GRIB file path.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    grib_path = args.grib or Path(cfg["dataset"]["grib_path"])
    if not grib_path.exists():
        raise FileNotFoundError(f"GRIB file not found: {grib_path}")

    summary = analyze_grib(grib_path, cfg.get("graphcast_contract", {}))

    out_dir = Path(cfg["outputs"]["dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = Path(cfg["outputs"]["inspect_json"])
    md_path = Path(cfg["outputs"]["inspect_md"])

    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    md_path.write_text(format_markdown_report(summary), encoding="utf-8")

    print(f"Wrote JSON summary: {json_path}")
    print(f"Wrote Markdown gap report: {md_path}")
    print(f"Base GraphCast ready: {summary['base_graphcast_ready']} ({len(summary['blockers'])} blockers)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
