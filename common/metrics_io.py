"""Standardized canonical variables, metrics CSV (with Windows file-lock fallback), NetCDF/Zarr, manifest, and plot writers."""

from __future__ import annotations

import csv
import datetime as dt
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

CANONICAL_VARS: Tuple[str, ...] = (
    "temp_2m_C",
    "msl_pressure_hPa",
    "geopotential_500hPa_m2s2",
    "wind_10m_speed_ms",
    "temp_850hPa_C",
    "wind_850hPa_speed_ms",
    "precip_6h_mm",
)

VAR_UNITS: Dict[str, str] = {
    "temp_2m_C": "degC",
    "msl_pressure_hPa": "hPa",
    "geopotential_500hPa_m2s2": "m2/s2",
    "wind_10m_speed_ms": "m/s",
    "temp_850hPa_C": "degC",
    "wind_850hPa_speed_ms": "m/s",
    "precip_6h_mm": "mm",
}

VAR_LONG_NAMES: Dict[str, str] = {
    "temp_2m_C": "2m Air Temperature (degC)",
    "msl_pressure_hPa": "Mean Sea Level Pressure (hPa)",
    "geopotential_500hPa_m2s2": "500 hPa Geopotential (m2/s2)",
    "wind_10m_speed_ms": "10m Wind Speed (m/s)",
    "temp_850hPa_C": "850 hPa Air Temperature (degC)",
    "wind_850hPa_speed_ms": "850 hPa Wind Speed (m/s)",
    "precip_6h_mm": "6-hour Accumulated Precipitation (mm)",
}

CSV_FIELDNAMES: List[str] = [
    "model",
    "variant",
    "init_time",
    "valid_time",
    "lead_hours",
    "variable",
    "pred_mean",
    "truth_mean",
    "rmse",
    "mae",
    "bias",
    "acc",
    "grid_deg",
    "lat_min",
    "lat_max",
    "lon_min",
    "lon_max",
    "n_lat",
    "n_lon",
]

ACC_NOTE = "acc is optional and set to NaN by default (no climatology baseline configured)."


def write_csv_with_fallback(
    csv_path: Path,
    fieldnames: Sequence[str],
    rows: Sequence[Dict[str, Any]],
) -> Path:
    """Write CSV to `csv_path`, falling back to a timestamped filename on Windows PermissionError (e.g. Excel lock)."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(fieldnames))
            writer.writeheader()
            writer.writerows(rows)
        return csv_path
    except PermissionError:
        stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        fallback_path = csv_path.with_name(f"{csv_path.stem}_{stamp}{csv_path.suffix}")
        print(
            f"[WARN] PermissionError writing {csv_path} (likely locked by Excel on Windows). "
            f"Writing fallback CSV: {fallback_path}"
        )
        with fallback_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(fieldnames))
            writer.writeheader()
            writer.writerows(rows)
        return fallback_path


def _pick_var(ds: xr.Dataset, candidates: Sequence[str]) -> Optional[str]:
    for name in candidates:
        if name in ds.data_vars:
            return name
    return None


def _normalize_spatial_coords(ds: xr.Dataset) -> xr.Dataset:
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
    if "lat" in ds.coords and ds["lat"].size > 1 and float(ds["lat"].values[0]) > float(ds["lat"].values[-1]):
        ds = ds.sortby("lat")
    if "lon" in ds.coords:
        lon = ds["lon"].values
        if np.any(lon < 0):
            ds = ds.assign_coords(lon=(ds["lon"] % 360.0)).sortby("lon")
        elif ds["lon"].size > 1 and float(lon[0]) > float(lon[-1]):
            ds = ds.sortby("lon")
    return ds


def extract_canonical_fields(ds: xr.Dataset, precip_supported: bool = True) -> xr.Dataset:
    """Convert GraphCast/CF/GRIB/external forecast dataset into canonical global variables."""
    ds = _normalize_spatial_coords(ds)
    if "batch" in ds.dims and ds.sizes["batch"] == 1:
        ds = ds.isel(batch=0, drop=True)

    out: Dict[str, xr.DataArray] = {}

    # 1. temp_2m_C
    t2m_name = _pick_var(ds, ("temp_2m_C", "2m_temperature", "t2m"))
    if t2m_name is not None:
        da = ds[t2m_name]
        if t2m_name != "temp_2m_C" and float(da.mean()) > 150.0:
            da = da - 273.15
        out["temp_2m_C"] = da.rename("temp_2m_C")

    # 2. msl_pressure_hPa
    msl_name = _pick_var(ds, ("msl_pressure_hPa", "mean_sea_level_pressure", "msl", "mslp"))
    if msl_name is not None:
        da = ds[msl_name]
        if msl_name != "msl_pressure_hPa" and float(da.mean()) > 5000.0:
            da = da / 100.0
        out["msl_pressure_hPa"] = da.rename("msl_pressure_hPa")

    # 3. geopotential_500hPa_m2s2
    z500_name = _pick_var(ds, ("geopotential_500hPa_m2s2", "z500"))
    if z500_name is not None:
        out["geopotential_500hPa_m2s2"] = ds[z500_name].rename("geopotential_500hPa_m2s2")
    else:
        z_name = _pick_var(ds, ("geopotential", "z"))
        if z_name is not None and "level" in ds[z_name].dims:
            out["geopotential_500hPa_m2s2"] = ds[z_name].sel(level=500, drop=True).rename("geopotential_500hPa_m2s2")

    # 4. wind_10m_speed_ms
    w10_name = _pick_var(ds, ("wind_10m_speed_ms", "wind10m_ms"))
    if w10_name is not None:
        out["wind_10m_speed_ms"] = ds[w10_name].rename("wind_10m_speed_ms")
    else:
        u10_name = _pick_var(ds, ("10m_u_component_of_wind", "u10", "u10m"))
        v10_name = _pick_var(ds, ("10m_v_component_of_wind", "v10", "v10m"))
        if u10_name is not None and v10_name is not None:
            out["wind_10m_speed_ms"] = xr.apply_ufunc(np.hypot, ds[u10_name], ds[v10_name]).rename("wind_10m_speed_ms")

    # 5. temp_850hPa_C
    t850_name = _pick_var(ds, ("temp_850hPa_C", "t850_C", "t850"))
    if t850_name is not None:
        da = ds[t850_name]
        if t850_name != "temp_850hPa_C" and float(da.mean()) > 150.0:
            da = da - 273.15
        out["temp_850hPa_C"] = da.rename("temp_850hPa_C")
    else:
        t_name = _pick_var(ds, ("temperature", "t"))
        if t_name is not None and "level" in ds[t_name].dims and 850 in ds["level"].values:
            da = ds[t_name].sel(level=850, drop=True)
            if float(da.mean()) > 150.0:
                da = da - 273.15
            out["temp_850hPa_C"] = da.rename("temp_850hPa_C")

    # 6. wind_850hPa_speed_ms
    w850_name = _pick_var(ds, ("wind_850hPa_speed_ms", "wind850_ms"))
    if w850_name is not None:
        out["wind_850hPa_speed_ms"] = ds[w850_name].rename("wind_850hPa_speed_ms")
    else:
        u_name = _pick_var(ds, ("u_component_of_wind", "u"))
        v_name = _pick_var(ds, ("v_component_of_wind", "v"))
        if u_name is not None and v_name is not None and "level" in ds[u_name].dims and 850 in ds["level"].values:
            out["wind_850hPa_speed_ms"] = xr.apply_ufunc(
                np.hypot,
                ds[u_name].sel(level=850, drop=True),
                ds[v_name].sel(level=850, drop=True),
            ).rename("wind_850hPa_speed_ms")

    # 7. precip_6h_mm
    if precip_supported:
        tp_name = _pick_var(ds, ("precip_6h_mm", "total_precipitation_6hr", "tp6h_mm", "tp"))
        if tp_name is not None:
            da = ds[tp_name]
            if tp_name in ("total_precipitation_6hr", "tp"):
                da = da * 1000.0
            out["precip_6h_mm"] = da.rename("precip_6h_mm")

    canon = xr.Dataset(out)
    for var_name in canon.data_vars:
        if canon[var_name].dtype != np.float32:
            canon[var_name] = canon[var_name].astype(np.float32)
        canon[var_name].attrs["units"] = VAR_UNITS.get(var_name, "")
        canon[var_name].attrs["long_name"] = VAR_LONG_NAMES.get(var_name, var_name)
    return canon


def infer_domain_info(ds: xr.Dataset) -> Dict[str, Any]:
    lats = ds["lat"].values
    lons = ds["lon"].values
    grid_deg = round(float(abs(lats[1] - lats[0])), 4) if len(lats) > 1 else 0.0
    return {
        "grid_deg": grid_deg,
        "lat_min": round(float(np.min(lats)), 4),
        "lat_max": round(float(np.max(lats)), 4),
        "lon_min": round(float(np.min(lons)), 4),
        "lon_max": round(float(np.max(lons)), 4),
        "n_lat": int(ds.sizes["lat"]),
        "n_lon": int(ds.sizes["lon"]),
    }


def compute_step_metrics(
    pred_canon: xr.Dataset,
    truth_canon: xr.Dataset,
    model: str,
    variant: str,
    init_dt: dt.datetime,
    lead_hours_list: Sequence[int],
    domain_info: Dict[str, Any],
    precip_supported: bool = True,
) -> List[Dict[str, Any]]:
    """Compute per-step metrics across all CANONICAL_VARS (writes 'NA' for unsupported tp and 'NaN' for acc)."""
    rows: List[Dict[str, Any]] = []
    for idx, lead_h in enumerate(lead_hours_list):
        valid_dt = init_dt + dt.timedelta(hours=int(lead_h))
        for var_name in CANONICAL_VARS:
            has_truth = var_name in truth_canon
            has_pred = (var_name in pred_canon) and (precip_supported or var_name != "precip_6h_mm")

            truth_mean: Any = "NA"
            if has_truth:
                t_arr = truth_canon[var_name].isel(time=idx)
                truth_mean = round(float(t_arr.mean()), 4)

            if has_pred and has_truth:
                p_arr = pred_canon[var_name].isel(time=idx)
                t_arr = truth_canon[var_name].isel(time=idx)
                diff = p_arr - t_arr
                pred_mean: Any = round(float(p_arr.mean()), 4)
                rmse: Any = round(float(np.sqrt((diff ** 2).mean())), 4)
                mae: Any = round(float(np.abs(diff).mean()), 4)
                bias: Any = round(float(diff.mean()), 4)
            elif has_pred:
                p_arr = pred_canon[var_name].isel(time=idx)
                pred_mean = round(float(p_arr.mean()), 4)
                rmse = "NA"
                mae = "NA"
                bias = "NA"
            else:
                pred_mean = "NA"
                rmse = "NA"
                mae = "NA"
                bias = "NA"

            rows.append({
                "model": model,
                "variant": variant,
                "init_time": init_dt.strftime("%Y-%m-%d %H:%M"),
                "valid_time": valid_dt.strftime("%Y-%m-%d %H:%M"),
                "lead_hours": int(lead_h),
                "variable": var_name,
                "pred_mean": pred_mean,
                "truth_mean": truth_mean,
                "rmse": rmse,
                "mae": mae,
                "bias": bias,
                "acc": "NaN",
                "grid_deg": domain_info["grid_deg"],
                "lat_min": domain_info["lat_min"],
                "lat_max": domain_info["lat_max"],
                "lon_min": domain_info["lon_min"],
                "lon_max": domain_info["lon_max"],
                "n_lat": domain_info["n_lat"],
                "n_lon": domain_info["n_lon"],
            })
    return rows


def build_forecast_dataset(
    init_times: Sequence[dt.datetime],
    lead_hours_list: Sequence[int],
    pred_slices: Sequence[xr.Dataset],
    precip_supported: bool = True,
) -> xr.Dataset:
    """Stack per-init canonical slices into standardized (init_time, lead_hours, lat, lon) NetCDF/Zarr dataset."""
    init_np = np.array([np.datetime64(t, "ns") for t in init_times], dtype="datetime64[ns]")
    leads_arr = np.array([int(h) for h in lead_hours_list], dtype=np.int32)

    normalized_slices: List[xr.Dataset] = []
    for t_init, ds in zip(init_times, pred_slices):
        ds_clean = ds.rename({"time": "lead_hours"}).assign_coords(lead_hours=leads_arr)
        for v in CANONICAL_VARS:
            if v not in ds_clean:
                ref = ds_clean[list(ds_clean.data_vars)[0]]
                ds_clean[v] = xr.full_like(ref, np.nan, dtype=np.float32)
                ds_clean[v].attrs["units"] = VAR_UNITS.get(v, "")
                ds_clean[v].attrs["long_name"] = VAR_LONG_NAMES.get(v, v)
                if v == "precip_6h_mm" and not precip_supported:
                    ds_clean[v].attrs["note"] = "Not predicted by this model (NA in metrics CSV)."
        normalized_slices.append(ds_clean)

    combined = xr.concat(normalized_slices, dim="init_time").assign_coords(init_time=init_np)
    valid_matrix = np.array(
        [[np.datetime64(t0 + dt.timedelta(hours=int(h)), "ns") for h in lead_hours_list] for t0 in init_times],
        dtype="datetime64[ns]",
    )
    combined = combined.assign_coords(valid_time=(("init_time", "lead_hours"), valid_matrix))
    combined.attrs["schema_version"] = "1.0"
    combined.attrs["acc_note"] = ACC_NOTE
    return combined


def _write_summary(rows: List[Dict[str, Any]], summary_path: Path) -> Dict[str, Any]:
    summary: Dict[str, Any] = {"acc_note": ACC_NOTE, "variables": {}}
    for var in CANONICAL_VARS:
        vrows = [r for r in rows if r["variable"] == var]
        if not vrows:
            continue
        rmses = [float(r["rmse"]) for r in vrows if r["rmse"] not in ("NA", "NaN", "", None)]
        maes = [float(r["mae"]) for r in vrows if r["mae"] not in ("NA", "NaN", "", None)]
        biases = [float(r["bias"]) for r in vrows if r["bias"] not in ("NA", "NaN", "", None)]
        summary["variables"][var] = {
            "count": len(vrows),
            "valid_eval_count": len(rmses),
            "mean_rmse": round(float(np.mean(rmses)), 4) if rmses else "NA",
            "mean_mae": round(float(np.mean(maes)), 4) if maes else "NA",
            "mean_bias": round(float(np.mean(biases)), 4) if biases else "NA",
            "mean_acc": "NaN",
        }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def _generate_individual_plots(
    rows: List[Dict[str, Any]],
    last_pred: Optional[xr.Dataset],
    last_truth: Optional[xr.Dataset],
    plots_dir: Path,
    model: str,
    variant: str,
    tag: str,
    last_label: str,
) -> List[str]:
    plots_dir.mkdir(parents=True, exist_ok=True)
    saved: List[str] = []

    numeric_vars = [
        v for v in CANONICAL_VARS
        if any(r["variable"] == v and r["pred_mean"] not in ("NA", "NaN", "") for r in rows)
    ]
    if numeric_vars:
        fig, axes = plt.subplots(len(numeric_vars), 1, figsize=(13, 2.8 * len(numeric_vars)), sharex=True)
        if len(numeric_vars) == 1:
            axes = [axes]
        for ax, var in zip(axes, numeric_vars):
            vr = [r for r in rows if r["variable"] == var]
            xs = list(range(len(vr)))
            if all(r["truth_mean"] not in ("NA", "NaN", "") for r in vr):
                ax.plot(xs, [float(r["truth_mean"]) for r in vr], label="ERA5 Truth", linewidth=1.6)
            ax.plot(xs, [float(r["pred_mean"]) for r in vr], label=f"{model} ({variant})", linestyle="--", linewidth=1.5)
            ax.set_ylabel(var)
            ax.grid(alpha=0.3)
            ax.legend(loc="upper right", fontsize=8)
        axes[-1].set_xlabel("Forecast Step Index")
        fig.suptitle(f"{model} ({variant}) Prediction vs ERA5 Truth ({tag})")
        fig.tight_layout()
        ts_path = plots_dir / "timeseries.png"
        fig.savefig(ts_path, dpi=150)
        plt.close(fig)
        saved.append(str(ts_path))

        eval_vars = [
            v for v in numeric_vars
            if any(r["variable"] == v and r["rmse"] not in ("NA", "NaN", "") for r in rows)
        ]
        if eval_vars:
            leads = sorted({int(r["lead_hours"]) for r in rows})
            fig, axes = plt.subplots(len(eval_vars), 2, figsize=(13, 2.6 * len(eval_vars)), sharex=True)
            if len(eval_vars) == 1:
                axes = np.array([axes])
            for r_idx, var in enumerate(eval_vars):
                mean_rmse = []
                mean_mae = []
                for lh in leads:
                    sub = [r for r in rows if r["variable"] == var and int(r["lead_hours"]) == lh and r["rmse"] not in ("NA", "NaN", "")]
                    mean_rmse.append(float(np.mean([float(x["rmse"]) for x in sub])) if sub else np.nan)
                    mean_mae.append(float(np.mean([float(x["mae"]) for x in sub])) if sub else np.nan)
                axes[r_idx, 0].plot(leads, mean_rmse, marker="o", linewidth=1.6, color="#dc2626")
                axes[r_idx, 0].set_ylabel(f"{var}\nRMSE")
                axes[r_idx, 0].grid(alpha=0.3)
                axes[r_idx, 1].plot(leads, mean_mae, marker="s", linewidth=1.6, color="#2563eb")
                axes[r_idx, 1].set_ylabel("MAE")
                axes[r_idx, 1].grid(alpha=0.3)
            axes[-1, 0].set_xlabel("Lead Time (hours)")
            axes[-1, 1].set_xlabel("Lead Time (hours)")
            fig.suptitle(f"{model} ({variant}) Error vs Lead Time ({tag})")
            fig.tight_layout()
            lm_path = plots_dir / "lead_metrics.png"
            fig.savefig(lm_path, dpi=150)
            plt.close(fig)
            saved.append(str(lm_path))

    if last_pred is not None and last_truth is not None:
        map_specs = [
            ("temp_2m_C", "RdYlBu_r", (-40.0, 40.0), 10.0),
            ("msl_pressure_hPa", "viridis", None, 10.0),
            ("geopotential_500hPa_m2s2", "viridis", None, 500.0),
            ("wind_10m_speed_ms", "plasma", (0.0, 25.0), 8.0),
        ]
        avail_specs = [s for s in map_specs if s[0] in last_pred and s[0] in last_truth]
        if avail_specs:
            fig, axes = plt.subplots(len(avail_specs), 3, figsize=(16, 4.0 * len(avail_specs)))
            if len(avail_specs) == 1:
                axes = np.array([axes])
            for r_idx, (var, cmap, vlims, err_lim) in enumerate(avail_specs):
                p_da = last_pred[var]
                t_da = last_truth[var]
                vmin, vmax = vlims if vlims is not None else (float(t_da.min()), float(t_da.max()))
                err_da = p_da - t_da
                p_da.plot(ax=axes[r_idx, 0], cmap=cmap, vmin=vmin, vmax=vmax)
                axes[r_idx, 0].set_title(f"{model} Pred: {var} ({last_label})")
                t_da.plot(ax=axes[r_idx, 1], cmap=cmap, vmin=vmin, vmax=vmax)
                axes[r_idx, 1].set_title(f"ERA5 Truth: {var}")
                err_da.plot(ax=axes[r_idx, 2], cmap="bwr", vmin=-err_lim, vmax=err_lim)
                axes[r_idx, 2].set_title(f"Error (Pred - Truth): {var}")
            fig.tight_layout()
            map_path = plots_dir / "spatial_step_final.png"
            fig.savefig(map_path, dpi=150)
            plt.close(fig)
            saved.append(str(map_path))

    html_rows = [
        r for r in rows
        if r["pred_mean"] not in ("NA", "NaN", "") and r["truth_mean"] not in ("NA", "NaN", "") and r["rmse"] not in ("NA", "NaN", "")
    ]
    if html_rows:
        html_path = plots_dir / "interactive.html"
        data_json = json.dumps(html_rows)
        html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{model} ({variant}) Eval ({tag})</title>
<style>
  body {{ font-family: system-ui, sans-serif; margin: 20px; background: #f8fafc; color: #0f172a; }}
  .controls {{ display: flex; flex-wrap: wrap; gap: 18px; background: #fff; padding: 14px 18px; border-radius: 8px; box-shadow: 0 1px 3px rgba(0,0,0,.1); margin-bottom: 16px; }}
  .ctrl {{ display: flex; flex-direction: column; font-size: 13px; min-width: 170px; }}
  canvas {{ background: #fff; border-radius: 8px; box-shadow: 0 1px 3px rgba(0,0,0,.1); width: 100%; max-width: 1200px; display: block; margin-bottom: 14px; }}
  .stats {{ font-size: 14px; font-weight: 600; margin-bottom: 10px; }}
</style>
</head>
<body>
<h2>{model} ({variant}) Prediction vs ERA5 Truth ({tag})</h2>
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
  ctx1.fillText('Blue: ERA5 Truth | Orange dashed: Pred | Red bands: Highlighted RMSE', pad, 20);
  ctx1.fillText(maxY.toFixed(2), 4, pad + 4); ctx1.fillText(minY.toFixed(2), 4, H - pad);
  const c2 = document.getElementById('c2'), ctx2 = c2.getContext('2d'), H2 = c2.height;
  ctx2.clearRect(0, 0, W, H2);
  const maxR = Math.max(...rmse, 1e-6);
  drawLine(ctx2, xs, rmse, 0, maxR, pad, W, H2, '#dc2626');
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
        saved.append(str(html_path))

    return saved


def save_run_outputs(
    run_dir: Path,
    model: str,
    variant: str,
    range_ddmmyy: str,
    stride_days: int,
    init_times: Sequence[dt.datetime],
    lead_hours_list: Sequence[int],
    rows: List[Dict[str, Any]],
    forecast_ds: Optional[xr.Dataset],
    domain_info: Dict[str, Any],
    hyperparams: Dict[str, Any],
    precip_supported: bool = True,
    last_pred: Optional[xr.Dataset] = None,
    last_truth: Optional[xr.Dataset] = None,
    last_label: str = "",
    skip_plots: bool = False,
    save_zarr: bool = False,
) -> Path:
    """Save metrics.csv (with PermissionError fallback), summary.json, forecast.nc, optional forecast.zarr, manifest.json, and plots."""
    run_dir.mkdir(parents=True, exist_ok=True)
    csv_path = write_csv_with_fallback(run_dir / "metrics.csv", CSV_FIELDNAMES, rows)

    summary_path = run_dir / "summary.json"
    summary = _write_summary(rows, summary_path)

    forecast_path = run_dir / "forecast.nc"
    zarr_path: Optional[Path] = None
    if forecast_ds is not None:
        forecast_ds.to_netcdf(forecast_path)
        if save_zarr:
            zarr_path = run_dir / "forecast.zarr"
            forecast_ds.to_zarr(zarr_path, mode="w")

    plot_files: List[str] = []
    if not skip_plots:
        plot_files = _generate_individual_plots(
            rows=rows,
            last_pred=last_pred,
            last_truth=last_truth,
            plots_dir=run_dir / "plots",
            model=model,
            variant=variant,
            tag=range_ddmmyy,
            last_label=last_label,
        )

    manifest = {
        "schema_version": "1.0",
        "model": model,
        "variant": variant,
        "range_ddmmyy": range_ddmmyy,
        "init_times": [t.strftime("%Y-%m-%dT%H:%M:%S") for t in init_times],
        "lead_hours": [int(h) for h in lead_hours_list],
        "stride_days": int(stride_days),
        "variables": list(CANONICAL_VARS),
        "precip_supported": bool(precip_supported),
        "domain": domain_info,
        "hyperparams": hyperparams,
        "acc_note": ACC_NOTE,
        "artifacts": {
            "metrics_csv": csv_path.name,
            "summary_json": summary_path.name,
            "forecast_nc": forecast_path.name if forecast_ds is not None else None,
            "forecast_zarr": zarr_path.name if zarr_path is not None else None,
            "plots_dir": "plots" if plot_files else None,
        },
    }
    manifest_path = run_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(f"\n=== Evaluation Summary: {model} ({variant}) | {range_ddmmyy} ===")
    print(f"{'Variable':<26} | {'Steps':>5} | {'Mean RMSE':>10} | {'Mean MAE':>10} | {'Mean Bias':>10} | {'ACC':>5}")
    print("-" * 80)
    for var, stats in summary["variables"].items():
        print(
            f"{var:<26} | {stats['count']:>5} | {str(stats['mean_rmse']):>10} | "
            f"{str(stats['mean_mae']):>10} | {str(stats['mean_bias']):>10} | {'NaN':>5}"
        )
    print(f"\n[note] {ACC_NOTE}")
    print(f"[DONE] Saved run artifacts in {run_dir}:")
    print(f"  - {manifest_path}")
    print(f"  - {csv_path}")
    print(f"  - {summary_path}")
    if forecast_ds is not None:
        print(f"  - {forecast_path}")
    if zarr_path is not None:
        print(f"  - {zarr_path}")
    for pf in plot_files:
        print(f"  - {pf}")
    return manifest_path
