"""GraphCast backend adapter (supports operational / gc_topmodel, graphcast 37L, and small 1.0 deg)."""

from __future__ import annotations

import dataclasses
import datetime as dt
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import xarray as xr

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from common.download_common import FALLBACK_MODELS, GCS_STATS_AND_SAMPLE, is_nonempty
from common.env_checks import detect_nvidia_gpus
import common.grib_normalizer as bridge
from common.era5_loader import check_era5_files, load_window_raw
from common.metrics_io import (
    build_forecast_dataset,
    compute_step_metrics,
    extract_canonical_fields,
    infer_domain_info,
)

MODEL_FILES: Dict[str, Tuple[str, Optional[float]]] = {
    "operational": (Path(FALLBACK_MODELS[2]).name, None),
    "graphcast": (Path(FALLBACK_MODELS[1]).name, None),
    "small": (Path(FALLBACK_MODELS[0]).name, 1.0),
}
MODEL_LEVELS: Dict[str, Tuple[int, ...]] = {
    "operational": bridge.EXPECTED_PRESSURE_LEVELS_HPA,
    "graphcast": bridge.EXPECTED_PRESSURE_LEVELS_37_HPA,
    "small": bridge.EXPECTED_PRESSURE_LEVELS_HPA,
}
STATS_FILES = [Path(s).name for s in GCS_STATS_AND_SAMPLE]


def check_required_files(
    variant: str,
    init_times: Sequence[dt.datetime],
    x_days: int,
    datasets_dir: Path,
    cache_root: Path,
) -> List[str]:
    gc_dir = cache_root / "gc_cache"
    missing: List[str] = []
    ckpt_name, _ = MODEL_FILES[variant]
    for fname in [ckpt_name] + STATS_FILES:
        p = gc_dir / fname
        if not is_nonempty(p):
            missing.append(str(p))
    missing.extend(check_era5_files(init_times, x_days, datasets_dir))
    return missing


def _load_static_override(datasets_dir: Path) -> Optional[xr.Dataset]:
    """Load native 0.25-deg ERA5 static fields (era5_static_025.grib) if present."""
    static_grib = datasets_dir / "era5_static_025.grib"
    if not is_nonempty(static_grib):
        return None
    ds_st = bridge.normalize_coords(bridge.open_grib_no_idx(static_grib))
    if "time" in ds_st.dims:
        ds_st = ds_st.isel(time=0, drop=True)
    out = {}
    if "z" in ds_st.data_vars:
        out["geopotential_at_surface"] = ds_st["z"]
    if "lsm" in ds_st.data_vars:
        out["land_sea_mask"] = ds_st["lsm"]
    return xr.Dataset(out) if len(out) == 2 else None


def _build_batch(
    sample_template: xr.Dataset,
    bridged: xr.Dataset,
    data_utils: Any,
    static_override: Optional[xr.Dataset] = None,
) -> xr.Dataset:
    static_src = static_override if static_override is not None else sample_template
    if (
        bridged.sizes["lat"] != static_src.sizes["lat"]
        or bridged.sizes["lon"] != static_src.sizes["lon"]
    ):
        tmpl = static_src.interp(lat=bridged["lat"], lon=bridged["lon"], method="linear")
    else:
        tmpl = static_src

    ds = bridged.expand_dims(batch=1)
    extra_coords = [c for c in ds.coords if c not in ("batch", "time", "lat", "lon", "level")]
    if extra_coords:
        ds = ds.drop_vars(extra_coords)
    for static_var in ("geopotential_at_surface", "land_sea_mask"):
        if static_var in tmpl:
            da = tmpl[static_var]
            ds[static_var] = da.isel(batch=0, drop=True) if "batch" in da.dims else da

    times = ds["time"].values
    rel_times = (times - times[1]).astype("timedelta64[ns]")
    ds = ds.assign_coords(
        time=("time", rel_times),
        datetime=(("batch", "time"), times[np.newaxis, :]),
    )
    if hasattr(data_utils, "add_tisr_var"):
        data_utils.add_tisr_var(ds)
    elif "toa_incident_solar_radiation" in tmpl:
        tisr = tmpl["toa_incident_solar_radiation"].isel(time=0, drop=True)
        ds["toa_incident_solar_radiation"] = tisr.expand_dims(time=ds.sizes["time"]).transpose(
            "batch", "time", "lat", "lon"
        )
    return ds


def run_graphcast(
    variant: str,
    init_times: Sequence[dt.datetime],
    x_days: int,
    datasets_dir: Path,
    cache_root: Path,
    batch_size: int = 1,
    precision: str = "bf16",
    device: str = "auto",
    seed: int = 0,
) -> Tuple[List[Dict[str, Any]], xr.Dataset, Dict[str, Any], Optional[xr.Dataset], Optional[xr.Dataset], str]:
    # Prevent XLA from preallocating 75-90% of GPU VRAM at startup (reduces OOM/memory ballooning)
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    if device == "cpu":
        os.environ["JAX_PLATFORMS"] = "cpu"
    elif device == "auto" and not detect_nvidia_gpus():
        os.environ.setdefault("JAX_PLATFORMS", "cpu")

    import haiku as hk
    import jax

    jax_devs = jax.devices()
    print(f"[graphcast:{variant}] JAX devices={jax_devs} | requested_device={device}")

    try:
        from weathernext.utils import autoregressive, casting, checkpoint, data_utils, normalization, rollout
        from weathernext.weathernext1_graph import graphcast
    except ImportError:
        from graphcast import autoregressive, casting, checkpoint, data_utils, graphcast, normalization, rollout

    gc_dir = cache_root / "gc_cache"
    ckpt_name, target_deg = MODEL_FILES[variant]
    target_levels = MODEL_LEVELS[variant]

    with (gc_dir / ckpt_name).open("rb") as f:
        ckpt = checkpoint.load(f, graphcast.CheckPoint)
    params, model_config, task_config = ckpt.params, ckpt.model_config, ckpt.task_config

    diffs_stddev = xr.load_dataset(gc_dir / "diffs_stddev_by_level.nc").compute()
    mean_by_level = xr.load_dataset(gc_dir / "mean_by_level.nc").compute()
    stddev_by_level = xr.load_dataset(gc_dir / "stddev_by_level.nc").compute()
    sample_template = xr.load_dataset(
        gc_dir / "source-era5_date-2022-01-01_res-1.0_levels-13_steps-01.nc"
    ).compute()
    static_override = _load_static_override(datasets_dir)

    @hk.transform_with_state
    def run_forward(mc, tc, inputs, targets_template, forcings):
        predictor = graphcast.GraphCast(mc, tc)
        if precision == "bf16":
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
        lambda rng, inputs, targets_template, forcings: run_forward.apply(
            params, {}, rng, model_config, task_config, inputs, targets_template, forcings
        )[0]
    )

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

    for b_start in range(0, len(init_times), batch_size):
        chunk_inits = list(init_times[b_start : b_start + batch_size])
        labels = ", ".join(d.strftime("%Y-%m-%d %H:%M") for d in chunk_inits)
        print(f"[graphcast:{variant}] Batch ({len(chunk_inits)}): [{labels}] (+{x_days}d / {lead_steps} steps, precision={precision})")

        batches: List[xr.Dataset] = []
        truth_canons: List[xr.Dataset] = []
        for t_init in chunk_inits:
            bridged, truth_canon = load_window_raw(
                datasets_dir,
                single_cache,
                press_cache,
                t_init,
                lead_steps,
                target_deg=target_deg,
                target_levels=target_levels,
                require_tp=True,
            )
            if domain_info is None:
                domain_info = infer_domain_info(truth_canon)
            batches.append(_build_batch(sample_template, bridged, data_utils, static_override=static_override))
            truth_canons.append(truth_canon)

        combined_batch = batches[0] if len(batches) == 1 else xr.concat(batches, dim="batch")
        inputs, targets, forcings = data_utils.extract_inputs_targets_forcings(
            combined_batch,
            target_lead_times=slice("6h", f"{lead_steps * 6}h"),
            **dataclasses.asdict(task_config),
        )
        preds = rollout.chunked_prediction(
            init_jitted,
            rng=jax.random.PRNGKey(int(seed)),
            inputs=inputs,
            targets_template=targets * np.nan,
            forcings=forcings,
        )
        for idx, t_init in enumerate(chunk_inits):
            p_raw = preds.isel(batch=idx, drop=True)
            valid_times = np.array(
                [np.datetime64(t_init + dt.timedelta(hours=h), "ns") for h in lead_hours_list],
                dtype="datetime64[ns]",
            )
            p_raw = p_raw.assign_coords(time=valid_times)
            p_canon = extract_canonical_fields(p_raw, precip_supported=True)
            t_canon = truth_canons[idx]
            pred_slices.append(p_canon)
            all_rows.extend(
                compute_step_metrics(
                    p_canon,
                    t_canon,
                    model="graphcast",
                    variant=variant,
                    init_dt=t_init,
                    lead_hours_list=lead_hours_list,
                    domain_info=domain_info or infer_domain_info(p_canon),
                    precip_supported=True,
                )
            )
            last_pred = p_canon.isel(time=-1)
            last_truth = t_canon.isel(time=-1)
            last_label = f"{(t_init + dt.timedelta(days=x_days)).strftime('%Y-%m-%d %H:%M')} +{x_days}d"

    forecast_ds = build_forecast_dataset(init_times, lead_hours_list, pred_slices, precip_supported=True)
    return all_rows, forecast_ds, (domain_info or {}), last_pred, last_truth, last_label
