"""Multi-window GraphCast prediction-vs-truth evaluation study (ddmmyy-ddmmyy).

For a user-specified date range `ddmmyy-ddmmyy` and window size `x` days:
  1. Verifies upfront that all required ERA5 GRIBs (single + pressure) and
     GraphCast model/stats files exist on disk (no network calls).
  2. Steps across the date range: conditions on `x` input days (extracting the
     GraphCast `[t - 6h, t]` state at the end of the input window), predicts the
     next `x` days (`x * 4` 6-hourly steps), and compares against ERA5 truth for
     the next `x` days.
  3. Saves:
     - `eval_study_<range>_results.csv` (per-step metrics & global means)
     - `eval_study_<range>_summary.json` (aggregated metrics)
     - `eval_study_<range>_timeseries.png` (static Prediction vs Truth plot)
     - `eval_study_<range>_interactive.html` (offline interactive plot with
       Smooth, Highlight, and Crop sliders)
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import datetime as dt
import functools
import json
import os
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inspect_grib_schema as bridge
from download_common import (
    FALLBACK_MODELS,
    GCS_STATS_AND_SAMPLE,
    gui_available,
    is_nonempty,
    resolve_single_grib,
)

MODEL_FILES = {
    "small": (Path(FALLBACK_MODELS[0]).name, 1.0),
    "operational": (Path(FALLBACK_MODELS[2]).name, None),
    "graphcast": (Path(FALLBACK_MODELS[1]).name, None),
}
MODEL_LEVELS = {
    "small": bridge.EXPECTED_PRESSURE_LEVELS_HPA,
    "operational": bridge.EXPECTED_PRESSURE_LEVELS_HPA,
    "graphcast": bridge.EXPECTED_PRESSURE_LEVELS_37_HPA,
}

STATS_FILES = [Path(s).name for s in GCS_STATS_AND_SAMPLE]


def parse_ddmmyy_range(range_str: str) -> tuple[dt.datetime, dt.datetime]:
    """Parse `ddmmyy-ddmmyy` into (start_dt, end_dt) at 00:00 UTC."""
    parts = range_str.strip().split("-")
    if len(parts) != 2 or any(len(p) != 6 or not p.isdigit() for p in parts):
        raise ValueError(f"Invalid range '{range_str}'. Expected format: ddmmyy-ddmmyy (e.g. 010124-310124).")
    start = dt.datetime.strptime(parts[0], "%d%m%y")
    end = dt.datetime.strptime(parts[1], "%d%m%y")
    if end <= start:
        raise ValueError(f"End date ({end.date()}) must be after start date ({start.date()}).")
    return start, end


def _months_in_span(start_dt: dt.datetime, end_dt: dt.datetime) -> list[tuple[int, int]]:
    months: list[tuple[int, int]] = []
    cur = dt.datetime(start_dt.year, start_dt.month, 1)
    stop = dt.datetime(end_dt.year, end_dt.month, 1)
    while cur <= stop:
        months.append((cur.year, cur.month))
        cur = dt.datetime(cur.year + 1, 1, 1) if cur.month == 12 else dt.datetime(cur.year, cur.month + 1, 1)
    return months


def check_required_files(
    start_dt: dt.datetime,
    end_dt: dt.datetime,
    x_days: int,
    datasets_dir: Path,
    cache_dir: Path,
    model_key: str,
) -> list[str]:
    """Verify all required GRIB, checkpoint, and stats files exist and are non-empty."""
    missing: list[str] = []
    ckpt_name, _ = MODEL_FILES[model_key]
    for fname in [ckpt_name, *STATS_FILES]:
        p = cache_dir / fname
        if not is_nonempty(p):
            missing.append(str(p))

    # Include 12h lookback before first init and x_days truth after last init
    span_start = start_dt - dt.timedelta(hours=12)
    span_end = end_dt + dt.timedelta(days=x_days)
    for y, m in _months_in_span(span_start, span_end):
        sp = resolve_single_grib(datasets_dir, y, m)
        if not is_nonempty(sp):
            missing.append(str(sp))
        pp = datasets_dir / "pressure_levels" / str(y) / f"era5_pressure_{y}_{m:02d}.grib"
        if not is_nonempty(pp):
            missing.append(str(pp))

    return missing


def _load_slice_for_window(
    datasets_dir: Path,
    single_cache: dict[Path, xr.Dataset],
    press_cache: dict[tuple[int, int], xr.Dataset],
    t_init: dt.datetime,
    lead_steps: int,
    target_deg: float | None,
    target_levels: tuple[int, ...] | None = None,
) -> xr.Dataset:
    t_first = t_init - dt.timedelta(hours=12)
    t_last = t_init + dt.timedelta(hours=6 * lead_steps)
    months = _months_in_span(t_first, t_last)

    single_paths: list[Path] = []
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

    ds_s = single_cache[single_paths[0]] if len(single_paths) == 1 else xr.concat([single_cache[p] for p in single_paths], dim="time")
    ds_p = press_cache[months[0]] if len(months) == 1 else xr.concat([press_cache[ym] for ym in months], dim="time")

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
    )
    if not report.ok or bridged is None:
        raise RuntimeError(f"Validation failed at {t_init.isoformat()}: {report.errors}")
    return bridged


def _build_batch(sample_template: xr.Dataset, bridged: xr.Dataset, data_utils) -> xr.Dataset:
    if (
        bridged.sizes["lat"] != sample_template.sizes["lat"]
        or bridged.sizes["lon"] != sample_template.sizes["lon"]
    ):
        # Interpolate static masks to target grid (e.g., 0.25 deg operational)
        tmpl = sample_template.interp(lat=bridged["lat"], lon=bridged["lon"], method="linear")
    else:
        tmpl = sample_template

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
        ds["toa_incident_solar_radiation"] = tisr.expand_dims(time=ds.sizes["time"]).transpose("batch", "time", "lat", "lon")
    return ds


def _extract_metrics(pred: xr.Dataset, truth: xr.Dataset, init_dt: dt.datetime) -> list[dict]:
    rows: list[dict] = []
    n_steps = pred.sizes["time"]
    for idx in range(n_steps):
        lead_h = (idx + 1) * 6
        valid_dt = init_dt + dt.timedelta(hours=lead_h)

        checks: list[tuple[str, xr.DataArray, xr.DataArray]] = [
            ("t2m_C", pred["2m_temperature"].isel(time=idx) - 273.15, truth["2m_temperature"].isel(time=idx) - 273.15),
            ("msl_hPa", pred["mean_sea_level_pressure"].isel(time=idx) / 100.0, truth["mean_sea_level_pressure"].isel(time=idx) / 100.0),
            ("z500", pred["geopotential"].sel(level=500).isel(time=idx), truth["geopotential"].sel(level=500).isel(time=idx)),
        ]
        if "10m_u_component_of_wind" in pred and "10m_v_component_of_wind" in pred:
            p_ws = np.hypot(pred["10m_u_component_of_wind"].isel(time=idx), pred["10m_v_component_of_wind"].isel(time=idx))
            t_ws = np.hypot(truth["10m_u_component_of_wind"].isel(time=idx), truth["10m_v_component_of_wind"].isel(time=idx))
            checks.append(("wind10m_ms", p_ws, t_ws))
        if "total_precipitation_6hr" in pred and "total_precipitation_6hr" in truth:
            checks.append(("tp6h_mm", pred["total_precipitation_6hr"].isel(time=idx) * 1000.0, truth["total_precipitation_6hr"].isel(time=idx) * 1000.0))

        for var_name, p_arr, t_arr in checks:
            diff = p_arr - t_arr
            rows.append({
                "init_time": init_dt.strftime("%Y-%m-%d %H:%M"),
                "valid_time": valid_dt.strftime("%Y-%m-%d %H:%M"),
                "lead_hours": lead_h,
                "variable": var_name,
                "pred_mean": round(float(p_arr.mean()), 4),
                "truth_mean": round(float(t_arr.mean()), 4),
                "rmse": round(float(np.sqrt((diff ** 2).mean())), 4),
                "mae": round(float(np.abs(diff).mean()), 4),
                "bias": round(float(diff.mean()), 4),
            })
    return rows


def _save_spatial_map(
    pred_step: xr.Dataset,
    truth_step: xr.Dataset,
    out_dir: Path,
    tag: str,
    label: str,
) -> Path:
    """Save a 3x3 spatial map (Pred | Truth | Error) for t2m, msl, and z500."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fields = [
        ("2m Temp (C)", pred_step["2m_temperature"] - 273.15, truth_step["2m_temperature"] - 273.15, "RdYlBu_r", (-40, 40), 10.0),
        ("MSL Pressure (hPa)", pred_step["mean_sea_level_pressure"] / 100.0, truth_step["mean_sea_level_pressure"] / 100.0, "viridis", None, 10.0),
        ("Z500 (m2/s2)", pred_step["geopotential"].sel(level=500), truth_step["geopotential"].sel(level=500), "viridis", None, 500.0),
    ]
    fig, axes = plt.subplots(len(fields), 3, figsize=(16, 4.2 * len(fields)))
    for row_idx, (title, p_da, t_da, cmap, vlims, err_lim) in enumerate(fields):
        vmin, vmax = vlims if vlims is not None else (float(t_da.min()), float(t_da.max()))
        err_da = p_da - t_da
        p_da.plot(ax=axes[row_idx, 0], cmap=cmap, vmin=vmin, vmax=vmax)
        axes[row_idx, 0].set_title(f"Pred {title} ({label})")
        t_da.plot(ax=axes[row_idx, 1], cmap=cmap, vmin=vmin, vmax=vmax)
        axes[row_idx, 1].set_title(f"ERA5 Truth {title}")
        err_da.plot(ax=axes[row_idx, 2], cmap="bwr", vmin=-err_lim, vmax=err_lim)
        axes[row_idx, 2].set_title(f"Error: Pred - Truth ({title})")
    fig.tight_layout()
    map_path = out_dir / f"eval_study_{tag}_map.png"
    fig.savefig(map_path, dpi=150)
    plt.close(fig)
    print(f"  - {map_path}")
    return map_path


def _write_outputs(rows: list[dict], out_dir: Path, tag: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"eval_study_{tag}_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Aggregated summary JSON
    summary: dict[str, dict] = {}
    for var in sorted({r["variable"] for r in rows}):
        vrows = [r for r in rows if r["variable"] == var]
        summary[var] = {
            "count": len(vrows),
            "mean_rmse": round(float(np.mean([r["rmse"] for r in vrows])), 4),
            "mean_mae": round(float(np.mean([r["mae"] for r in vrows])), 4),
            "mean_bias": round(float(np.mean([r["bias"] for r in vrows])), 4),
        }
    json_path = out_dir / f"eval_study_{tag}_summary.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Static PNG plot (Prediction vs Truth global means over time)
    plot_vars = [v for v in ("t2m_C", "msl_hPa", "z500", "wind10m_ms") if any(r["variable"] == v for r in rows)]
    fig, axes = plt.subplots(len(plot_vars), 1, figsize=(13, 3.2 * len(plot_vars)), sharex=True)
    if len(plot_vars) == 1:
        axes = [axes]
    for ax, var in zip(axes, plot_vars):
        vr = [r for r in rows if r["variable"] == var]
        xs = range(len(vr))
        ax.plot(xs, [r["truth_mean"] for r in vr], label="ERA5 Truth", linewidth=1.6)
        ax.plot(xs, [r["pred_mean"] for r in vr], label="GraphCast Pred", linestyle="--", linewidth=1.5)
        ax.set_ylabel(var)
        ax.grid(alpha=0.3)
        ax.legend(loc="upper right")
    axes[-1].set_xlabel("Forecast Valid Step Index")
    fig.suptitle(f"GraphCast Prediction vs ERA5 Truth ({tag})")
    fig.tight_layout()
    png_path = out_dir / f"eval_study_{tag}_timeseries.png"
    fig.savefig(png_path, dpi=150)
    plt.close(fig)

    # Self-contained offline interactive HTML with Smooth, Highlight, and Crop sliders
    html_path = out_dir / f"eval_study_{tag}_interactive.html"
    data_json = json.dumps(rows)
    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>GraphCast Eval Study ({tag})</title>
<style>
  body {{ font-family: system-ui, sans-serif; margin: 20px; background: #f8fafc; color: #0f172a; }}
  .controls {{ display: flex; flex-wrap: wrap; gap: 18px; background: #fff; padding: 14px 18px; border-radius: 8px; box-shadow: 0 1px 3px rgba(0,0,0,.1); margin-bottom: 16px; }}
  .ctrl {{ display: flex; flex-direction: column; font-size: 13px; min-width: 170px; }}
  canvas {{ background: #fff; border-radius: 8px; box-shadow: 0 1px 3px rgba(0,0,0,.1); width: 100%; max-width: 1200px; display: block; margin-bottom: 14px; }}
  .stats {{ font-size: 14px; font-weight: 600; margin-bottom: 10px; }}
</style>
</head>
<body>
<h2>GraphCast Prediction vs ERA5 Truth ({tag})</h2>
<div class="controls">
  <div class="ctrl"><label>Variable</label><select id="varSel"></select></div>
  <div class="ctrl"><label>Smooth Window: <span id="smoothVal">1</span></label><input id="smooth" type="range" min="1" max="25" value="1"></div>
  <div class="ctrl"><label>Crop Start: <span id="cStartVal">0</span></label><input id="cStart" type="range" min="0" max="0" value="0"></div>
  <div class="ctrl"><label>Crop End: <span id="cEndVal">0</span></label><input id="cEnd" type="range" min="0" max="0" value="0"></div>
  <div class="ctrl"><label>Highlight RMSE &gt; <span id="hlVal">9999</span></label><input id="hl" type="range" min="0" max="100" value="100"></div>
</div>
<div class="stats" id="stats"></div>
<canvas id="c1" width="1150" height="360"></canvas>
<canvas id="c2" width="1150" height="220"></canvas>
<script>
const ROWS = {data_json};
const vars = [...new Set(ROWS.map(r => r.variable))];
const varSel = document.getElementById('varSel');
vars.forEach(v => {{ const o = document.createElement('option'); o.value = v; o.textContent = v; varSel.appendChild(o); }});
const smoothEl = document.getElementById('smooth'), cStartEl = document.getElementById('cStart'), cEndEl = document.getElementById('cEnd'), hlEl = document.getElementById('hl');

function movingAvg(arr, w) {{
  if (w <= 1) return arr.slice();
  return arr.map((_, i) => {{
    const s = Math.max(0, i - Math.floor(w / 2)), e = Math.min(arr.length, s + w);
    let sum = 0; for (let j = s; j < e; j++) sum += arr[j];
    return sum / (e - s);
  }});
}}

function resetCrop() {{
  const vr = ROWS.filter(r => r.variable === varSel.value);
  cStartEl.max = Math.max(0, vr.length - 2); cStartEl.value = 0;
  cEndEl.max = Math.max(1, vr.length - 1); cEndEl.value = Math.max(0, vr.length - 1);
  const maxRmse = Math.max(...vr.map(r => r.rmse), 1);
  hlEl.max = Math.ceil(maxRmse * 100); hlEl.value = Math.ceil(maxRmse * 100);
  draw();
}}

function drawLine(ctx, xs, ys, minY, maxY, pad, W, H, color, dash=[]) {{
  ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = 2; ctx.setLineDash(dash); ctx.beginPath();
  xs.forEach((x, i) => {{
    const px = pad + (x / Math.max(1, xs.length - 1)) * (W - 2 * pad);
    const py = H - pad - ((ys[i] - minY) / Math.max(1e-9, maxY - minY)) * (H - 2 * pad);
    if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
  }});
  ctx.stroke(); ctx.restore();
}}

function draw() {{
  const vrAll = ROWS.filter(r => r.variable === varSel.value);
  const s = Math.min(+cStartEl.value, +cEndEl.value - 1), e = Math.max(s + 1, +cEndEl.value);
  document.getElementById('cStartVal').textContent = s; document.getElementById('cEndVal').textContent = e;
  const w = +smoothEl.value; document.getElementById('smoothVal').textContent = w;
  const hlThresh = +hlEl.value / 100.0; document.getElementById('hlVal').textContent = hlThresh.toFixed(2);
  const vr = vrAll.slice(s, e + 1);
  const truth = movingAvg(vr.map(r => r.truth_mean), w), pred = movingAvg(vr.map(r => r.pred_mean), w);
  const rmse = movingAvg(vr.map(r => r.rmse), w);
  const avgRmse = vr.reduce((a, b) => a + b.rmse, 0) / vr.length;
  document.getElementById('stats').textContent = `Points: ${{vr.length}} | Range: ${{vr[0].valid_time}} -> ${{vr[vr.length-1].valid_time}} | Mean RMSE: ${{avgRmse.toFixed(3)}}`;

  const c1 = document.getElementById('c1'), ctx1 = c1.getContext('2d'), W = c1.width, H = c1.height, pad = 45;
  ctx1.clearRect(0, 0, W, H);
  const allY = truth.concat(pred), minY = Math.min(...allY), maxY = Math.max(...allY);
  const xs = vr.map((_, i) => i);
  vr.forEach((r, i) => {{
    if (r.rmse >= hlThresh) {{
      const px = pad + (i / Math.max(1, xs.length - 1)) * (W - 2 * pad);
      ctx1.fillStyle = 'rgba(239, 68, 68, 0.22)'; ctx1.fillRect(px - 4, pad, 8, H - 2 * pad);
    }}
  }});
  drawLine(ctx1, xs, truth, minY, maxY, pad, W, H, '#2563eb');
  drawLine(ctx1, xs, pred, minY, maxY, pad, W, H, '#ea580c', [6, 4]);
  ctx1.fillStyle = '#0f172a'; ctx1.font = '12px sans-serif';
  ctx1.fillText('Blue: ERA5 Truth | Orange dashed: GraphCast Pred | Red bands: Highlighted RMSE', pad, 20);
  ctx1.fillText(maxY.toFixed(2), 4, pad + 4); ctx1.fillText(minY.toFixed(2), 4, H - pad);

  const c2 = document.getElementById('c2'), ctx2 = c2.getContext('2d'), H2 = c2.height;
  ctx2.clearRect(0, 0, W, H2);
  const minR = 0, maxR = Math.max(...rmse, 1e-6);
  drawLine(ctx2, xs, rmse, minR, maxR, pad, W, H2, '#dc2626');
  ctx2.fillStyle = '#0f172a'; ctx2.font = '12px sans-serif';
  ctx2.fillText('RMSE over cropped window', pad, 20);
  ctx2.fillText(maxR.toFixed(2), 4, pad + 4); ctx2.fillText('0', 12, H2 - pad);
}}
[varSel].forEach(el => el.addEventListener('change', resetCrop));
[smoothEl, cStartEl, cEndEl, hlEl].forEach(el => el.addEventListener('input', draw));
resetCrop();
</script>
</body>
</html>
"""
    html_path.write_text(html_content, encoding="utf-8")

    # Terminal glimpse for headless HPC monitoring
    print(f"\n=== Evaluation Summary ({tag}) ===")
    print(f"{'Variable':<12} | {'Steps':>5} | {'Mean RMSE':>10} | {'Mean MAE':>10} | {'Mean Bias':>10}")
    print("-" * 59)
    for var, stats in summary.items():
        print(
            f"{var:<12} | {stats['count']:>5} | {stats['mean_rmse']:>10.4f} | "
            f"{stats['mean_mae']:>10.4f} | {stats['mean_bias']:>10.4f}"
        )

    lead_hours = sorted({int(r["lead_hours"]) for r in rows})
    if lead_hours:
        sample_leads = sorted({lead_hours[0], lead_hours[len(lead_hours) // 2], lead_hours[-1]})
        glimpse_vars = [v for v in ("t2m_C", "msl_hPa", "z500") if v in summary]
        if glimpse_vars:
            print("\nLead-time RMSE glimpse:")
            for lh in sample_leads:
                parts = []
                for var in glimpse_vars:
                    vals = [r["rmse"] for r in rows if r["variable"] == var and int(r["lead_hours"]) == lh]
                    if vals:
                        parts.append(f"{var}={np.mean(vals):.3f}")
                if parts:
                    print(f"  +{lh:03d}h: " + " | ".join(parts))

    print(f"\n[DONE] Saved:\n  - {csv_path}\n  - {json_path}\n  - {png_path}\n  - {html_path}")


def run_study(
    range_str: str,
    x_days: int,
    stride_days: int | None,
    model_key: str,
    datasets_dir: Path,
    cache_dir: Path,
    out_dir: Path,
    batch_size: int = 1,
    num_shards: int = 1,
    shard_id: int = 0,
    check_only: bool = False,
) -> int:
    if shard_id < 0 or shard_id >= num_shards:
        raise ValueError(f"Invalid --shard-id {shard_id} for --num-shards {num_shards}.")
    if batch_size < 1:
        raise ValueError("--batch-size must be >= 1.")

    start_dt, end_dt = parse_ddmmyy_range(range_str)
    missing = check_required_files(start_dt, end_dt, x_days, datasets_dir, cache_dir, model_key)
    if missing:
        print(f"[FAIL] Missing required files ({len(missing)}):")
        for m in missing[:25]:
            print(f"  - {m}")
        return 1

    print(f"[PASS] All required GRIB, checkpoint, and stats files found for {range_str}.")
    if check_only:
        return 0

    import haiku as hk
    import jax
    try:
        from weathernext.utils import autoregressive, casting, checkpoint, data_utils, normalization, rollout
        from weathernext.weathernext1_graph import graphcast
    except ImportError:
        from graphcast import autoregressive, casting, checkpoint, data_utils, graphcast, normalization, rollout

    ckpt_name, target_deg = MODEL_FILES[model_key]
    with (cache_dir / ckpt_name).open("rb") as f:
        ckpt = checkpoint.load(f, graphcast.CheckPoint)
    params, model_config, task_config = ckpt.params, ckpt.model_config, ckpt.task_config

    diffs_stddev = xr.load_dataset(cache_dir / "diffs_stddev_by_level.nc").compute()
    mean_by_level = xr.load_dataset(cache_dir / "mean_by_level.nc").compute()
    stddev_by_level = xr.load_dataset(cache_dir / "stddev_by_level.nc").compute()
    sample_template = xr.load_dataset(cache_dir / "source-era5_date-2022-01-01_res-1.0_levels-13_steps-01.nc").compute()

    @hk.transform_with_state
    def run_forward(mc, tc, inputs, targets_template, forcings):
        predictor = graphcast.GraphCast(mc, tc)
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
    step_days = stride_days or x_days
    all_inits: list[dt.datetime] = []
    cur_init = start_dt + dt.timedelta(days=x_days)
    while cur_init <= end_dt:
        all_inits.append(cur_init)
        cur_init += dt.timedelta(days=step_days)

    shard_inits = all_inits[shard_id::num_shards]
    if not shard_inits:
        print("[FAIL] No evaluation windows assigned to this shard.")
        return 1

    single_cache: dict[Path, xr.Dataset] = {}
    press_cache: dict[tuple[int, int], xr.Dataset] = {}
    all_rows: list[dict] = []
    last_pred: xr.Dataset | None = None
    last_truth: xr.Dataset | None = None
    last_init: dt.datetime | None = None

    for b_start in range(0, len(shard_inits), batch_size):
        chunk_inits = shard_inits[b_start : b_start + batch_size]
        labels = ", ".join(d.strftime("%Y-%m-%d") for d in chunk_inits)
        print(f"[eval] Batch ({len(chunk_inits)} windows): [{labels}] (+{x_days}d -> {lead_steps} steps)")

        batches = [
            _build_batch(
                sample_template,
                _load_slice_for_window(
                    datasets_dir,
                    single_cache,
                    press_cache,
                    t_init,
                    lead_steps,
                    target_deg,
                    target_levels=MODEL_LEVELS[model_key],
                ),
                data_utils,
            )
            for t_init in chunk_inits
        ]
        combined_batch = batches[0] if len(batches) == 1 else xr.concat(batches, dim="batch")

        inputs, targets, forcings = data_utils.extract_inputs_targets_forcings(
            combined_batch,
            target_lead_times=slice("6h", f"{lead_steps * 6}h"),
            **dataclasses.asdict(task_config),
        )
        preds = rollout.chunked_prediction(
            init_jitted,
            rng=jax.random.PRNGKey(0),
            inputs=inputs,
            targets_template=targets * np.nan,
            forcings=forcings,
        )
        for idx, t_init in enumerate(chunk_inits):
            all_rows.extend(_extract_metrics(preds.isel(batch=idx), targets.isel(batch=idx), t_init))
        last_pred = preds.isel(batch=-1, time=-1)
        last_truth = targets.isel(batch=-1, time=-1)
        last_init = chunk_inits[-1]

    tag = range_str.replace("-", "_")
    if num_shards > 1:
        tag = f"{tag}_shard{shard_id}of{num_shards}"
    _write_outputs(all_rows, out_dir, tag)
    if last_pred is not None and last_truth is not None and last_init is not None:
        valid_str = (last_init + dt.timedelta(days=x_days)).strftime("%Y-%m-%d")
        _save_spatial_map(last_pred, last_truth, out_dir, tag, f"{valid_str} +{x_days}d")
    return 0


def _detect_gpus() -> list[str]:
    """Detect available NVIDIA GPUs via nvidia-smi (falls back to empty list on CPU/no nvidia-smi)."""
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        gpus = [line.strip() for line in res.stdout.splitlines() if line.strip()]
        if gpus:
            return gpus
    except Exception:
        pass
    return []


def _merge_shard_outputs(out_dir: Path, base_tag: str, num_shards: int) -> None:
    """Merge per-shard CSVs into a single combined CSV, JSON summary, PNG, and interactive HTML."""
    merged_rows: list[dict] = []
    for sid in range(num_shards):
        shard_csv = out_dir / f"eval_study_{base_tag}_shard{sid}of{num_shards}_results.csv"
        if shard_csv.exists():
            with shard_csv.open("r", encoding="utf-8") as f:
                merged_rows.extend(csv.DictReader(f))
    if not merged_rows:
        return
    for r in merged_rows:
        r["lead_hours"] = int(r["lead_hours"])
        for k in ("pred_mean", "truth_mean", "rmse", "mae", "bias"):
            r[k] = float(r[k])
    merged_rows.sort(key=lambda r: (r["init_time"], r["lead_hours"], r["variable"]))
    _write_outputs(merged_rows, out_dir, base_tag)


def _prompt_gui(gpus: list[str]) -> tuple[str, int, str, int, int, int, bool]:
    """Show Tkinter GUI form for all evaluation study inputs."""
    import tkinter as tk
    from tkinter import messagebox, ttk

    n_gpus = len(gpus)
    root = tk.Tk()
    root.title("GraphCast Evaluation Study Setup")
    root.resizable(False, False)
    frm = ttk.Frame(root, padding=16)
    frm.grid(sticky="nsew")

    gpu_text = (
        f"Detected {n_gpus} GPU(s): " + " | ".join(gpus)
        if gpus
        else "Detected 0 NVIDIA GPUs (CPU mode)"
    )
    ttk.Label(frm, text=gpu_text, foreground="#1d4ed8", font=("Segoe UI", 9, "bold")).grid(
        row=0, column=0, columnspan=2, sticky="w", pady=(0, 12)
    )

    ttk.Label(frm, text="Date Range (ddmmyy-ddmmyy):").grid(row=1, column=0, sticky="w", pady=4)
    range_var = tk.StringVar(value="010124-310124")
    ttk.Entry(frm, textvariable=range_var, width=28).grid(row=1, column=1, sticky="w", padx=(10, 0))

    ttk.Label(frm, text="Model:").grid(row=2, column=0, sticky="w", pady=4)
    model_labels = [
        "operational (0.25 deg, 13 levels - H100)",
        "small (1.0 deg, 13 levels - low VRAM)",
    ]
    model_var = tk.StringVar(value=model_labels[0])
    ttk.Combobox(frm, textvariable=model_var, values=model_labels, state="readonly", width=36).grid(
        row=2, column=1, sticky="w", padx=(10, 0)
    )

    ttk.Label(frm, text="Forecast Window x (days):").grid(row=3, column=0, sticky="w", pady=4)
    days_var = tk.StringVar(value="10")
    ttk.Combobox(frm, textvariable=days_var, values=["2", "3", "5", "7", "10", "14"], width=12).grid(
        row=3, column=1, sticky="w", padx=(10, 0)
    )

    ttk.Label(frm, text="Parallel GPU Batch Size:").grid(row=4, column=0, sticky="w", pady=4)
    batch_var = tk.StringVar(value="1")
    ttk.Combobox(frm, textvariable=batch_var, values=["1", "2", "4", "8"], width=12).grid(
        row=4, column=1, sticky="w", padx=(10, 0)
    )

    ttk.Label(frm, text="GPU / Slurm Parallelism:").grid(row=5, column=0, sticky="w", pady=4)
    if n_gpus > 1:
        par_options = [
            f"Auto-parallel across all {n_gpus} GPUs (recommended)",
            "Single worker (1 GPU)",
            "Custom Slurm shards",
        ]
    else:
        par_options = [
            "Single worker (1 GPU / CPU)",
            "Custom Slurm shards (multi-node)",
        ]
    par_var = tk.StringVar(value=par_options[0])
    par_combo = ttk.Combobox(frm, textvariable=par_var, values=par_options, state="readonly", width=36)
    par_combo.grid(row=5, column=1, sticky="w", padx=(10, 0))

    ttk.Label(frm, text="Custom Shards / Shard ID:").grid(row=6, column=0, sticky="w", pady=4)
    shard_frm = ttk.Frame(frm)
    shard_frm.grid(row=6, column=1, sticky="w", padx=(10, 0))
    shards_var = tk.StringVar(value=str(max(1, n_gpus)))
    sid_var = tk.StringVar(value="0")
    shards_entry = ttk.Entry(shard_frm, textvariable=shards_var, width=6, state="disabled")
    sid_entry = ttk.Entry(shard_frm, textvariable=sid_var, width=6, state="disabled")
    ttk.Label(shard_frm, text="Total:").grid(row=0, column=0)
    shards_entry.grid(row=0, column=1, padx=(4, 10))
    ttk.Label(shard_frm, text="ID:").grid(row=0, column=2)
    sid_entry.grid(row=0, column=3, padx=(4, 0))

    def _on_par_change(_evt=None) -> None:
        state = "normal" if "Custom" in par_var.get() else "disabled"
        shards_entry.configure(state=state)
        sid_entry.configure(state=state)

    par_combo.bind("<<ComboboxSelected>>", _on_par_change)

    result: dict = {"ok": False}

    def _run() -> None:
        raw_range = range_var.get().strip()
        try:
            parse_ddmmyy_range(raw_range)
        except ValueError as exc:
            messagebox.showerror("Invalid Date Range", str(exc), parent=root)
            return

        if not days_var.get().strip().isdigit() or int(days_var.get().strip()) < 1:
            messagebox.showerror("Invalid Days", "Forecast window x must be an integer >= 1.", parent=root)
            return
        if not batch_var.get().strip().isdigit() or int(batch_var.get().strip()) < 1:
            messagebox.showerror("Invalid Batch Size", "Batch size must be an integer >= 1.", parent=root)
            return

        x_days = int(days_var.get().strip())
        batch_size = int(batch_var.get().strip())
        model_key = "operational" if model_var.get().startswith("operational") else "small"

        par_choice = par_var.get()
        launch_multi_gpu = False
        num_shards = 1
        shard_id = 0
        if par_choice.startswith("Auto-parallel"):
            launch_multi_gpu = True
            num_shards = n_gpus
        elif "Custom" in par_choice:
            if not shards_var.get().strip().isdigit() or not sid_var.get().strip().isdigit():
                messagebox.showerror("Invalid Shards", "Shard count and ID must be integers.", parent=root)
                return
            num_shards = int(shards_var.get().strip())
            shard_id = int(sid_var.get().strip())
            if num_shards < 1 or shard_id < 0 or shard_id >= num_shards:
                messagebox.showerror("Invalid Shards", f"Need total >= 1 and 0 <= ID < {num_shards}.", parent=root)
                return

        result.update({
            "ok": True,
            "args": (raw_range, x_days, model_key, batch_size, num_shards, shard_id, launch_multi_gpu),
        })
        root.destroy()

    btns = ttk.Frame(frm)
    btns.grid(row=7, column=0, columnspan=2, sticky="e", pady=(14, 0))
    ttk.Button(btns, text="Cancel", command=root.destroy).grid(row=0, column=0, padx=(0, 8))
    ttk.Button(btns, text="Run Evaluation Study", command=_run).grid(row=0, column=1)
    root.mainloop()

    if not result["ok"]:
        raise SystemExit("Evaluation cancelled by user.")
    return result["args"]


def _prompt_interactive(use_gui: bool = True) -> tuple[str, int, str, int, int, int, bool]:
    """Prompt user for all study parameters (GUI dialog when available, else terminal)."""
    gpus = _detect_gpus()
    if use_gui and gui_available():
        return _prompt_gui(gpus)
    n_gpus = len(gpus)

    print("\n=== GraphCast Evaluation Study (Interactive Setup) ===")
    if gpus:
        print(f"Detected {n_gpus} GPU(s):")
        for idx, desc in enumerate(gpus):
            print(f"  GPU {idx}: {desc}")
    else:
        print("Detected 0 NVIDIA GPUs (CPU mode).")

    while True:
        raw_range = input("\nEnter date range (ddmmyy-ddmmyy, e.g. 010124-310124): ").strip()
        try:
            parse_ddmmyy_range(raw_range)
            break
        except ValueError as exc:
            print(f"  Invalid range: {exc}")

    while True:
        raw_model = input("Select model [1 = operational 0.25° (H100), 2 = small 1.0°] (default: 1): ").strip()
        if raw_model in ("", "1", "operational"):
            model_key = "operational"
            break
        if raw_model in ("2", "small"):
            model_key = "small"
            break
        print("  Please enter 1 (operational) or 2 (small).")

    def _ask_int(prompt: str, default: int, min_val: int = 1, max_val: int | None = None) -> int:
        while True:
            raw = input(f"{prompt} (default: {default}): ").strip()
            if not raw:
                return default
            if raw.lstrip("-").isdigit():
                val = int(raw)
                if val >= min_val and (max_val is None or val <= max_val):
                    return val
            print(f"  Please enter an integer >= {min_val}" + (f" and <= {max_val}" if max_val else "") + ".")

    x_days = _ask_int("Forecast window x in days (predict next x days)", default=10, min_val=1)
    batch_size = _ask_int("Parallel windows per GPU batch (e.g. 2-4 on H100)", default=1, min_val=1)

    launch_multi_gpu = False
    num_shards = 1
    shard_id = 0

    print("\nGPU / Slurm Parallelism:")
    if n_gpus > 1:
        print("  1) Single worker (1 GPU)")
        print(f"  2) Auto-parallel across all {n_gpus} detected GPUs (recommended)")
        print("  3) Custom Slurm / manual shard count")
        while True:
            choice = input("Select parallelism [1-3] (default: 2): ").strip() or "2"
            if choice == "1":
                break
            if choice == "2":
                launch_multi_gpu = True
                num_shards = n_gpus
                break
            if choice == "3":
                num_shards = _ask_int("Total parallel Slurm workers", default=n_gpus, min_val=1)
                if num_shards > 1:
                    shard_id = _ask_int("This worker's 0-indexed shard ID", default=0, min_val=0, max_val=num_shards - 1)
                break
            print("  Please enter 1, 2, or 3.")
    else:
        print("  1) Single worker (recommended for 1 GPU / CPU)")
        print("  2) Custom Slurm / manual shard count (multi-node)")
        while True:
            choice = input("Select parallelism [1-2] (default: 1): ").strip() or "1"
            if choice == "1":
                break
            if choice == "2":
                num_shards = _ask_int("Total parallel Slurm workers", default=2, min_val=1)
                if num_shards > 1:
                    shard_id = _ask_int("This worker's 0-indexed shard ID", default=0, min_val=0, max_val=num_shards - 1)
                break
            print("  Please enter 1 or 2.")

    mode_desc = f"auto-{n_gpus}gpu" if launch_multi_gpu else f"shard={shard_id}/{num_shards}"
    print(
        f"\n[config] range={raw_range} | model={model_key} | days={x_days} | "
        f"batch_size={batch_size} | {mode_desc}\n"
    )
    return raw_range, x_days, model_key, batch_size, num_shards, shard_id, launch_multi_gpu


def main() -> int:
    parser = argparse.ArgumentParser(description="Run ddmmyy-ddmmyy GraphCast prediction-vs-truth study.")
    parser.add_argument("--range", default=None, help="Date range ddmmyy-ddmmyy (prompts interactively if omitted)")
    parser.add_argument("--days", type=int, default=10, help="Window size x in days (predict next x days, default: 10)")
    parser.add_argument("--stride-days", type=int, default=None, help="Step between windows in days (default: --days)")
    parser.add_argument("--model", choices=list(MODEL_FILES.keys()), default="operational", help="operational (0.25 deg, 13L), graphcast (0.25 deg, 37L), or small (1.0 deg, 13L)")
    parser.add_argument("--batch-size", type=int, default=1, help="Parallel forecast windows per GPU batch (e.g. 2-4 on H100)")
    parser.add_argument("--num-shards", type=int, default=1, help="Total parallel workers/GPUs for Slurm array sharding")
    parser.add_argument("--shard-id", type=int, default=0, help="0-indexed worker/GPU shard ID")
    parser.add_argument("--datasets-dir", type=Path, default=Path("datasets"))
    parser.add_argument("--cache-dir", type=Path, default=Path("outputs/gc_cache"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--check-only", action="store_true", help="Only verify required files exist without running inference")
    parser.add_argument("--no-gui", action="store_true", help="Force terminal prompts instead of GUI")
    args = parser.parse_args()

    if args.datasets_dir == Path("datasets") and not args.datasets_dir.exists() and Path("datasets_2026").exists():
        args.datasets_dir = Path("datasets_2026")
        print("[info] Using detected dataset directory: datasets_2026")

    launch_multi_gpu = False
    if args.range is None:
        range_str, x_days, model_key, batch_size, num_shards, shard_id, launch_multi_gpu = _prompt_interactive(
            use_gui=not args.no_gui
        )
    else:
        range_str, x_days, model_key, batch_size, num_shards, shard_id = (
            args.range,
            args.days,
            args.model,
            args.batch_size,
            args.num_shards,
            args.shard_id,
        )

    if launch_multi_gpu and not args.check_only:
        start_dt, end_dt = parse_ddmmyy_range(range_str)
        missing = check_required_files(start_dt, end_dt, x_days, args.datasets_dir, args.cache_dir, model_key)
        if missing:
            print(f"[FAIL] Missing required files ({len(missing)}):")
            for m in missing[:25]:
                print(f"  - {m}")
            return 1

        procs: list[subprocess.Popen] = []
        for sid in range(num_shards):
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(sid)
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--range", range_str,
                "--days", str(x_days),
                "--model", model_key,
                "--batch-size", str(batch_size),
                "--num-shards", str(num_shards),
                "--shard-id", str(sid),
                "--datasets-dir", str(args.datasets_dir),
                "--cache-dir", str(args.cache_dir),
                "--out-dir", str(args.out_dir),
            ]
            if args.stride_days is not None:
                cmd.extend(["--stride-days", str(args.stride_days)])
            print(f"[launch] Worker {sid}/{num_shards} pinned to GPU {sid}")
            procs.append(subprocess.Popen(cmd, env=env))

        rc = max(p.wait() for p in procs)
        if rc != 0:
            print(f"[FAIL] One or more GPU workers failed (exit code {rc}).")
            return rc
        _merge_shard_outputs(args.out_dir, range_str.replace("-", "_"), num_shards)
        return 0

    return run_study(
        range_str=range_str,
        x_days=x_days,
        stride_days=args.stride_days,
        model_key=model_key,
        datasets_dir=args.datasets_dir,
        cache_dir=args.cache_dir,
        out_dir=args.out_dir,
        batch_size=batch_size,
        num_shards=num_shards,
        shard_id=shard_id,
        check_only=args.check_only,
    )


if __name__ == "__main__":
    raise SystemExit(main())
