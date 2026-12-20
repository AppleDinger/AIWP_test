"""Convert a bounded time-slice of the ERA5 GRIB file to standardized NetCDF4."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import xarray as xr
import yaml


def load_config(config_path: Path) -> dict[str, Any]:
    """Load YAML configuration from disk."""
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def convert_bounded_slice(
    grib_path: Path,
    nc_path: Path,
    num_steps: int,
    start_index: int = 0,
    netcdf_format: str = "NETCDF4",
) -> dict[str, Any]:
    """Export a bounded slice [start_index : start_index + num_steps] to NetCDF."""
    if num_steps <= 0:
        raise ValueError("num_steps must be positive.")

    with xr.open_dataset(grib_path, engine="cfgrib") as ds:
        total_steps = int(ds.sizes["time"])
        end_index = min(start_index + num_steps, total_steps)
        if start_index < 0 or start_index >= total_steps:
            raise ValueError(f"start_index {start_index} out of range [0, {total_steps}).")

        subset = ds.isel(time=slice(start_index, end_index)).load()
        subset.attrs["source_grib"] = grib_path.name
        subset.attrs["onboarding_note"] = (
            "Bounded India-only ERA5 subset exported for schema inspection; "
            "NOT sufficient for global base GraphCast inference."
        )

        nc_path.parent.mkdir(parents=True, exist_ok=True)
        encoding = {var: {"zlib": True, "complevel": 4} for var in subset.data_vars}
        subset.to_netcdf(nc_path, format=netcdf_format, encoding=encoding)

        return {
            "nc_path": str(nc_path),
            "dims": {k: int(v) for k, v in subset.sizes.items()},
            "variables": list(subset.data_vars.keys()),
            "file_size_bytes": nc_path.stat().st_size,
        }


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert a bounded GRIB slice to standardized NetCDF4.")
    parser.add_argument("--config", type=Path, default=Path("configs/onboarding.yaml"), help="Path to onboarding YAML.")
    parser.add_argument("--num-steps", type=int, default=None, help="Number of 6-hourly steps to export.")
    parser.add_argument("--start-index", type=int, default=0, help="Starting time index.")
    parser.add_argument("--output", type=Path, default=None, help="Override output NetCDF path.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    grib_path = Path(cfg["dataset"]["grib_path"])
    nc_path = args.output or Path(cfg["outputs"]["nc_path"])
    num_steps = args.num_steps or int(cfg["conversion"]["default_num_steps"])
    nc_format = cfg["conversion"].get("netcdf_format", "NETCDF4")

    if not grib_path.exists():
        raise FileNotFoundError(f"GRIB file not found: {grib_path}")

    info = convert_bounded_slice(grib_path, nc_path, num_steps=num_steps, start_index=args.start_index, netcdf_format=nc_format)
    print(f"Exported NetCDF: {info['nc_path']} ({info['file_size_bytes']:,} bytes)")
    print(f"Dims: {info['dims']} | Variables: {info['variables']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
