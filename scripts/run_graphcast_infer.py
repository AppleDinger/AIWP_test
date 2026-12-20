"""Guarded handoff CLI for a single base GraphCast prediction (eval_steps=1)."""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr
import yaml


def load_config(config_path: Path) -> dict[str, Any]:
    """Load YAML configuration from disk."""
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def validate_preflight(cfg: dict[str, Any], nc_path: Path, eval_steps: int) -> list[str]:
    """Validate runtime, checkpoint, and NetCDF schema before any GraphCast rollout."""
    blockers: list[str] = []
    contract = cfg.get("graphcast_contract", {})
    handoff = cfg.get("ncpor_handoff", {})

    if eval_steps != 1:
        blockers.append(f"Onboarding contract requires eval_steps=1 (got {eval_steps}).")

    for pkg in ("jax", "jaxlib", "haiku", "graphcast"):
        if importlib.util.find_spec(pkg) is None:
            blockers.append(f"Missing Python package '{pkg}' in active environment.")

    ckpt = str(handoff.get("checkpoint_path", ""))
    if not ckpt or "TODO" in ckpt or not Path(ckpt).exists():
        blockers.append(f"Base GraphCast checkpoint not verified/found: '{ckpt}'.")

    if not nc_path.exists():
        blockers.append(f"Input NetCDF not found: '{nc_path}'.")
        return blockers

    with xr.open_dataset(nc_path) as ds:
        lats = ds["latitude"].values
        lons = ds["longitude"].values
        lat_span = float(np.max(lats) - np.min(lats))
        lon_span = float(np.max(lons) - np.min(lons))
        if lat_span < 170.0 or lon_span < contract.get("expected_global_lon_span_deg", 359.0):
            blockers.append(
                f"Input NetCDF is regional (lat span {lat_span:.2f} deg, lon span {lon_span:.2f} deg); "
                "base GraphCast requires global coverage."
            )

        if "isobaricInhPa" not in ds.coords and "level" not in ds.coords:
            blockers.append("Input NetCDF lacks pressure-level vertical coordinate (isobaricInhPa/level).")

        present = set(ds.data_vars.keys())
        missing_surface = [v for v in contract.get("required_surface_vars", []) if v not in present]
        if missing_surface:
            blockers.append(f"Input NetCDF missing surface variables: {missing_surface} (present: {sorted(present)}).")

        missing_pressure = [v for v in contract.get("required_pressure_vars", []) if v not in present]
        if missing_pressure:
            blockers.append(f"Input NetCDF missing pressure-level variables: {missing_pressure}.")

        missing_static = [v for v in contract.get("required_static_or_forcing_vars", []) if v not in present]
        if missing_static:
            blockers.append(f"Input NetCDF missing static/forcing variables: {missing_static}.")

    return blockers


def main() -> int:
    parser = argparse.ArgumentParser(description="Guarded preflight/handoff CLI for 1-step base GraphCast inference.")
    parser.add_argument("--config", type=Path, default=Path("configs/onboarding.yaml"), help="Path to onboarding YAML.")
    parser.add_argument("--input-nc", type=Path, default=None, help="Override input NetCDF path.")
    parser.add_argument("--eval-steps", type=int, default=1, help="Number of rollout steps (contract: 1).")
    args = parser.parse_args()

    cfg = load_config(args.config)
    nc_path = args.input_nc or Path(cfg["outputs"]["nc_path"])
    blockers = validate_preflight(cfg, nc_path, eval_steps=args.eval_steps)

    if blockers:
        print("PREFLIGHT BLOCKED — Base GraphCast inference cannot run:")
        for idx, b in enumerate(blockers, start=1):
            print(f"  {idx}. {b}")
        print("\nHandoff Action: Resolve blockers on NCPOR GPU node (see .planning/ROADMAP.md Phase 3).")
        return 2

    print("Preflight passed. Ready for NCPOR GPU 1-step base GraphCast execution (eval_steps=1).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
