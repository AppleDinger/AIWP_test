"""Minimal GraphCast inference proof-of-concept (Colab free tier / local Linux).

Uses DeepMind's official low-resolution checkpoint:
  GraphCast_small - ERA5 1979-2015 - resolution 1.0 - pressure levels 13 - mesh 2to5 - precipitation input and output.npz

Downloads weights, normalization stats, and (optionally) a 1.0-deg sample ERA5
NetCDF from the public `dm_graphcast` GCS bucket, runs a short autoregressive
rollout, and saves a verification plot + NetCDF output under `outputs/`.
"""

from __future__ import annotations

import argparse
import functools
from pathlib import Path

import haiku as hk
import jax
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from graphcast import autoregressive
from graphcast import casting
from graphcast import checkpoint
from graphcast import data_utils
from graphcast import graphcast
from graphcast import normalization
from graphcast import rollout

GCS_BUCKET = "dm_graphcast"
CKPT_NAME = (
    "GraphCast_small - ERA5 1979-2015 - resolution 1.0 - "
    "pressure levels 13 - mesh 2to5 - precipitation input and output.npz"
)
SAMPLE_NC = "source-era5_date-2022-01-01_res-1.0_levels-13_steps-01.nc"


def _load_gcs_assets(cache_dir: Path):
    import gcsfs

    fs = gcsfs.GCSFileSystem(token="anon")
    cache_dir.mkdir(parents=True, exist_ok=True)

    def fetch(remote_subpath: str) -> Path:
        local = cache_dir / Path(remote_subpath).name
        if not local.exists():
            print(f"[fetch] gs://{GCS_BUCKET}/{remote_subpath} -> {local}")
            fs.get(f"{GCS_BUCKET}/{remote_subpath}", str(local))
        return local

    ckpt_path = fetch(f"params/{CKPT_NAME}")
    diffs_path = fetch("stats/diffs_stddev_by_level.nc")
    mean_path = fetch("stats/mean_by_level.nc")
    std_path = fetch("stats/stddev_by_level.nc")
    sample_path = fetch(f"dataset/{SAMPLE_NC}")
    return ckpt_path, diffs_path, mean_path, std_path, sample_path


def run_poc(
    cache_dir: Path,
    out_dir: Path,
    bridged_nc: Path | None = None,
    eval_steps: int = 4,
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

    example_batch = xr.load_dataset(sample_path).compute()

    # If a local GRIB-bridged 1.0-deg NetCDF is provided, splice its dynamic vars
    # onto the sample batch template (preserving static masks & batch/time dims).
    if bridged_nc is not None:
        local_ds = xr.load_dataset(bridged_nc).compute()
        for var in local_ds.data_vars:
            if var in example_batch.data_vars and local_ds[var].sizes.get("time", 0) >= 2:
                # Replace the first 2 input timesteps (t-6h, t)
                example_batch[var][dict(batch=0, time=slice(0, 2))] = local_ds[var].isel(time=slice(0, 2)).values

    inputs, targets, forcings = data_utils.extract_inputs_targets_forcings(
        example_batch,
        target_lead_times=slice("6h", f"{eval_steps * 6}h"),
        **dataclasses_asdict(task_config),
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

    init_jitted = jax.jit(lambda rng, i, t, f: run_forward.apply(params, {}, rng, model_config, task_config, i, t, f)[0])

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

    # Verification plot: 2m_temperature at final rollout step
    t2m_c = predictions["2m_temperature"].isel(batch=0, time=-1) - 273.15
    fig, ax = plt.subplots(figsize=(10, 5))
    t2m_c.plot(ax=ax, cmap="RdYlBu_r")
    ax.set_title(f"GraphCast_small PoC: 2m Temperature (+{eval_steps * 6}h, deg C)")
    fig.tight_layout()
    fig.savefig(out_dir / "graphcast_poc_t2m.png", dpi=150)
    plt.close(fig)

    print(f"[DONE] Saved prediction -> {out_nc}")
    return out_nc


def dataclasses_asdict(obj):
    import dataclasses
    return dataclasses.asdict(obj)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run GraphCast_small PoC inference.")
    parser.add_argument("--cache-dir", type=Path, default=Path("outputs/gc_cache"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--bridged-nc", type=Path, default=None, help="Optional 1.0-deg bridged NetCDF from inspect_grib_schema.py")
    parser.add_argument("--steps", type=int, default=4, help="6h rollout steps (default: 4 = 24h)")
    args = parser.parse_args()
    run_poc(args.cache_dir, args.out_dir, bridged_nc=args.bridged_nc, eval_steps=args.steps)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
