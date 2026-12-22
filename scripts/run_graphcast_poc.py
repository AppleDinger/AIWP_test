"""Colab / Linux GraphCast_small inference PoC with built-in 2-day ERA5 download & verification.

Downloads 2 consecutive global days of hourly ERA5 (1.0-deg grid) from CDS:
  - Day 1 (12:00 & 18:00 UTC + hourly tp lookback) -> GraphCast 2-step input
  - Day 2 (00:00, 06:00, 12:00, 18:00 UTC)           -> Next-day verification truth

Runs DeepMind's official low-resolution checkpoint:
  GraphCast_small - ERA5 1979-2015 - resolution 1.0 - pressure levels 13 - mesh 2to5 - precipitation input and output.npz

Saves `outputs/graphcast_poc_pred.nc`, prints per-step RMSE vs Day 2 ERA5, and
writes a 3-panel verification plot `outputs/graphcast_poc_t2m.png`.
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import haiku as hk
import jax
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

try:
    from weathernext.utils import autoregressive
    from weathernext.utils import casting
    from weathernext.utils import checkpoint
    from weathernext.utils import data_utils
    from weathernext.utils import normalization
    from weathernext.utils import rollout
    from weathernext.weathernext1_graph import graphcast
except ImportError:
    from graphcast import autoregressive
    from graphcast import casting
    from graphcast import checkpoint
    from graphcast import data_utils
    from graphcast import graphcast
    from graphcast import normalization
    from graphcast import rollout

import inspect_grib_schema as bridge

GCS_BUCKET = "dm_graphcast"
CKPT_NAME = (
    "GraphCast_small - ERA5 1979-2015 - resolution 1.0 - "
    "pressure levels 13 - mesh 2to5 - precipitation input and output.npz"
)
SAMPLE_NC = "source-era5_date-2022-01-01_res-1.0_levels-13_steps-01.nc"

CDS_SINGLE_VARS = [
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "2m_temperature",
    "mean_sea_level_pressure",
    "total_precipitation",
]
CDS_PRESSURE_VARS = [
    "geopotential",
    "specific_humidity",
    "temperature",
    "u_component_of_wind",
    "v_component_of_wind",
    "vertical_velocity",
]
CDS_LEVELS_13 = [str(lvl) for lvl in bridge.EXPECTED_PRESSURE_LEVELS_HPA]
ALL_HOURS = [f"{h:02d}:00" for h in range(24)]


def download_2day_era5(
    era5_dir: Path,
    year: str = "2024",
    month: str = "01",
    day1: str = "01",
    day2: str = "02",
    single_grib: Path | None = None,
    press_grib: Path | None = None,
) -> tuple[Path, Path]:
    """Download 2 global days of 1.0-deg hourly ERA5 from CDS (or reuse cached GRIBs)."""
    era5_dir.mkdir(parents=True, exist_ok=True)
    single_path = single_grib or (era5_dir / f"era5_single_{year}_{month}_{day1}_{day2}.grib")
    press_path = press_grib or (era5_dir / f"era5_pressure_{year}_{month}_{day1}_{day2}.grib")

    need_single = not (single_path.exists() and single_path.stat().st_size > 0)
    need_press = not (press_path.exists() and press_path.stat().st_size > 0)
    client = None
    if need_single or need_press:
        import cdsapi
        client = cdsapi.Client()

    if need_single:
        part = single_path.with_suffix(".grib.part")
        print(f"[CDS] Downloading 2-day global single-level (1.0 deg) -> {single_path.name}")
        client.retrieve(
            "reanalysis-era5-single-levels",
            {
                "product_type": ["reanalysis"],
                "variable": CDS_SINGLE_VARS,
                "year": [year],
                "month": [month],
                "day": [day1, day2],
                "time": ALL_HOURS,
                "grid": ["1.0", "1.0"],
                "data_format": "grib",
                "download_format": "unarchived",
            },
        ).download(str(part))
        part.replace(single_path)
    else:
        print(f"[skip] {single_path}")

    if need_press:
        part = press_path.with_suffix(".grib.part")
        print(f"[CDS] Downloading 2-day global pressure-level (1.0 deg) -> {press_path.name}")
        client.retrieve(
            "reanalysis-era5-pressure-levels",
            {
                "product_type": ["reanalysis"],
                "variable": CDS_PRESSURE_VARS,
                "year": [year],
                "month": [month],
                "day": [day1, day2],
                "time": ALL_HOURS,
                "pressure_level": CDS_LEVELS_13,
                "grid": ["1.0", "1.0"],
                "data_format": "grib",
                "download_format": "unarchived",
            },
        ).download(str(part))
        part.replace(press_path)
    else:
        print(f"[skip] {press_path}")

    return single_path, press_path


def _load_gcs_assets(cache_dir: Path):
    cache_dir.mkdir(parents=True, exist_ok=True)
    fs = None

    def fetch(remote_subpath: str) -> Path:
        nonlocal fs
        local = cache_dir / Path(remote_subpath).name
        if not (local.exists() and local.stat().st_size > 0):
            if fs is None:
                import gcsfs
                fs = gcsfs.GCSFileSystem(token="anon")
            print(f"[GCS] Fetching {remote_subpath} -> {local}")
            fs.get(f"{GCS_BUCKET}/{remote_subpath}", str(local))
        return local

    ckpt_path = fetch(f"params/{CKPT_NAME}")
    diffs_path = fetch("stats/diffs_stddev_by_level.nc")
    mean_path = fetch("stats/mean_by_level.nc")
    std_path = fetch("stats/stddev_by_level.nc")
    sample_path = fetch(f"dataset/{SAMPLE_NC}")
    return ckpt_path, diffs_path, mean_path, std_path, sample_path


def _build_batch_from_2day(
    sample_template: xr.Dataset,
    bridged_6step: xr.Dataset,
) -> xr.Dataset:
    """Build a 6-step GraphCast batch (2 inputs + 4 targets) with static masks & TISR."""
    n_times = bridged_6step.sizes["time"]
    times_ns = bridged_6step["time"].values.astype("datetime64[ns]")
    rel_time = times_ns - times_ns[1]  # [-6h, 0h, +6h, +12h, +18h, +24h]

    data_vars: dict[str, tuple[tuple[str, ...], np.ndarray]] = {}
    for var in bridged_6step.data_vars:
        da = bridged_6step[var]
        arr = np.expand_dims(da.values, axis=0)  # add batch=1
        data_vars[var] = (("batch",) + da.dims, arr)

    # Static fields from DeepMind's 1.0-deg template
    for static_var in ("geopotential_at_surface", "land_sea_mask"):
        data_vars[static_var] = (
            sample_template[static_var].dims,
            sample_template[static_var].values,
        )

    ds = xr.Dataset(
        data_vars,
        coords={
            "batch": [0],
            "time": rel_time,
            "lat": bridged_6step["lat"].values,
            "lon": bridged_6step["lon"].values,
            "level": bridged_6step["level"].values,
            "datetime": (("batch", "time"), times_ns[np.newaxis, :]),
        },
    )
    # Recompute TOA incident solar radiation for the actual 2-day timestamps
    data_utils.add_tisr_var(ds)
    return ds


def run_poc(
    cache_dir: Path,
    out_dir: Path,
    download_2day: bool = True,
    year: str = "2024",
    month: str = "01",
    day1: str = "01",
    day2: str = "02",
    eval_steps: int = 4,
    single_grib: Path | None = None,
    press_grib: Path | None = None,
) -> Path:
    ckpt_path, diffs_path, mean_path, std_path, sample_path = _load_gcs_assets(cache_dir)

    with ckpt_path.open("rb") as f:
        ckpt = checkpoint.load(f, graphcast.CheckPoint)
    params = ckpt.params
    model_config = ckpt.model_config
    task_config = ckpt.task_config

    diffs_stddev = xr.load_dataset(diffs_path).compute()
    mean_by_level = xr.load_dataset(mean_path).compute()
    stddev_by_level = xr.load_dataset(std_path).compute()
    sample_template = xr.load_dataset(sample_path).compute()

    if download_2day:
        single_grib, press_grib = download_2day_era5(
            cache_dir / "era5_2day",
            year=year,
            month=month,
            day1=day1,
            day2=day2,
            single_grib=single_grib,
            press_grib=press_grib,
        )
        ds_s = bridge.open_grib_no_idx(single_grib)
        ds_p = bridge.open_grib_no_idx(press_grib)
        init_time = np.datetime64(f"{year}-{month}-{day1}T18:00:00", "ns")
        bridged, report = bridge.validate_and_bridge(
            ds_s, ds_p, init_time=init_time, lead_steps=eval_steps
        )
        if not report.ok or bridged is None:
            raise RuntimeError(f"2-day GRIB validation failed: {report.errors}")
        print("[PASS] 2-day GRIB schema validated:", report.summary)
        eval_batch = _build_batch_from_2day(sample_template, bridged)
    else:
        eval_batch = sample_template

    inputs, targets, forcings = data_utils.extract_inputs_targets_forcings(
        eval_batch,
        target_lead_times=slice("6h", f"{eval_steps * 6}h"),
        **dataclasses.asdict(task_config),
    )

    @hk.transform_with_state
    def run_forward(model_config, task_config, inputs, targets_template, forcings):
        predictor = graphcast.GraphCast(model_config, task_config)
        predictor = casting.Bfloat16Cast(predictor)
        predictor = normalization.InputsAndResiduals(
            predictor,
            diffs_stddev_by_level=diffs_stddev,
            mean_by_level=mean_by_level,
            stddev_by_level=stddev_by_level,
        )
        predictor = autoregressive.Predictor(predictor, gradient_checkpointing=True)
        return predictor(inputs, targets_template=targets_template, forcings=forcings)

    init_jitted = jax.jit(
        lambda rng, i, t, f: run_forward.apply(params, {}, rng, model_config, task_config, i, t, f)[0]
    )

    predictions = rollout.chunked_prediction(
        functools.partial(init_jitted, jax.random.PRNGKey(0)),
        rng=jax.random.PRNGKey(0),
        inputs=inputs,
        targets_template=targets * np.nan,
        forcings=forcings,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    out_nc = out_dir / "graphcast_poc_pred.nc"
    predictions.to_netcdf(out_nc)

    # Next-day verification against Day 2 ERA5 truth
    if download_2day:
        print("\n=== Next-day (Day 2) Verification RMSE ===")
        for step_idx in range(predictions.sizes["time"]):
            lead_h = (step_idx + 1) * 6
            t2m_rmse = float(np.sqrt(((predictions["2m_temperature"].isel(time=step_idx) - targets["2m_temperature"].isel(time=step_idx)) ** 2).mean()))
            msl_rmse = float(np.sqrt(((predictions["mean_sea_level_pressure"].isel(time=step_idx) - targets["mean_sea_level_pressure"].isel(time=step_idx)) ** 2).mean()))
            z500_rmse = float(np.sqrt(((predictions["geopotential"].sel(level=500).isel(time=step_idx) - targets["geopotential"].sel(level=500).isel(time=step_idx)) ** 2).mean()))
            print(f"  +{lead_h:02d}h | t2m RMSE: {t2m_rmse:.2f} K | msl RMSE: {msl_rmse / 100:.2f} hPa | z500 RMSE: {z500_rmse:.1f} m^2/s^2")

        pred_c = predictions["2m_temperature"].isel(batch=0, time=-1) - 273.15
        truth_c = targets["2m_temperature"].isel(batch=0, time=-1) - 273.15
        err_c = pred_c - truth_c

        fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
        pred_c.plot(ax=axes[0], cmap="RdYlBu_r", vmin=-40, vmax=40)
        axes[0].set_title(f"Predicted 2m Temp (+{eval_steps * 6}h, C)")
        truth_c.plot(ax=axes[1], cmap="RdYlBu_r", vmin=-40, vmax=40)
        axes[1].set_title(f"ERA5 Truth 2m Temp ({year}-{month}-{day2} 18:00, C)")
        err_c.plot(ax=axes[2], cmap="bwr", vmin=-10, vmax=10)
        axes[2].set_title("Error: Pred - Truth (C)")
        fig.tight_layout()
        fig.savefig(out_dir / "graphcast_poc_t2m.png", dpi=150)
        plt.close(fig)
    else:
        t2m_c = predictions["2m_temperature"].isel(batch=0, time=-1) - 273.15
        fig, ax = plt.subplots(figsize=(10, 5))
        t2m_c.plot(ax=ax, cmap="RdYlBu_r")
        ax.set_title(f"GraphCast_small PoC: 2m Temperature (+{eval_steps * 6}h, deg C)")
        fig.tight_layout()
        fig.savefig(out_dir / "graphcast_poc_t2m.png", dpi=150)
        plt.close(fig)

    print(f"[DONE] Saved prediction -> {out_nc} and plot -> {out_dir / 'graphcast_poc_t2m.png'}")
    return out_nc


def main() -> int:
    parser = argparse.ArgumentParser(description="Run GraphCast_small PoC with 2-day ERA5 download & verification.")
    parser.add_argument("--cache-dir", type=Path, default=Path("outputs/gc_cache"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--sample-only", action="store_true", help="Skip CDS 2-day download and use DeepMind sample NetCDF")
    parser.add_argument("--year", type=str, default="2024")
    parser.add_argument("--month", type=str, default="01")
    parser.add_argument("--day1", type=str, default="01")
    parser.add_argument("--day2", type=str, default="02")
    parser.add_argument("--steps", type=int, default=4, help="6h rollout steps (default: 4 = 24h)")
    parser.add_argument("--single-grib", type=Path, default=None, help="Optional pre-downloaded 2-day single-level GRIB")
    parser.add_argument("--press-grib", type=Path, default=None, help="Optional pre-downloaded 2-day pressure-level GRIB")
    args = parser.parse_args()

    run_poc(
        cache_dir=args.cache_dir,
        out_dir=args.out_dir,
        download_2day=not args.sample_only,
        year=args.year,
        month=args.month,
        day1=args.day1,
        day2=args.day2,
        eval_steps=args.steps,
        single_grib=args.single_grib,
        press_grib=args.press_grib,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
