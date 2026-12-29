# Output, CSV, NetCDF/Zarr, and Manifest Schema

Every model run writes a self-contained folder under `outputs/<model>/<run_id>/` (for example `outputs/graphcast/010124_310124_operational_h00_d10_s10/`).

---

## 1. Canonical Global Variables

| Variable | Units | Definition | GraphCast (`gc_topmodel`) | FourCastNet | Pangu-Weather |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `temp_2m_C` | `degC` | 2-meter air temperature | Numeric | Numeric | Numeric |
| `msl_pressure_hPa` | `hPa` | Mean sea-level pressure | Numeric | Numeric | Numeric |
| `geopotential_500hPa_m2s2` | `m2/s2` | 500 hPa geopotential | Numeric | Numeric | Numeric |
| `wind_10m_speed_ms` | `m/s` | 10-meter wind speed `hypot(u10, v10)` | Numeric | Numeric | Numeric |
| `temp_850hPa_C` | `degC` | 850 hPa air temperature | Numeric | Numeric | Numeric |
| `wind_850hPa_speed_ms` | `m/s` | 850 hPa wind speed `hypot(u850, v850)` | Numeric | Numeric | Numeric |
| `precip_6h_mm` | `mm` | 6-hour accumulated precipitation | Numeric | `NA` | `NA` |

---

## 2. `metrics.csv` Schema (with Windows File-Lock Fallback)

Columns:
```text
model,variant,init_time,valid_time,lead_hours,variable,pred_mean,truth_mean,rmse,mae,bias,acc,grid_deg,lat_min,lat_max,lon_min,lon_max,n_lat,n_lon
```

- **`acc`:** Always written as `NaN` (reserved/optional for future climatology-backed ACC runs; documented in `manifest.json` and `summary.json`).
- **`precip_6h_mm`:** Kept as a row in every model's CSV. For Pangu (and FourCastNet without `tp`), `pred_mean`, `rmse`, `mae`, and `bias` are written as `NA`, while `truth_mean` is populated from ERA5 truth when available.
- **Windows Excel `PermissionError` Fallback:** If `metrics.csv` (or comparison CSVs) is locked open in Excel on Windows, `write_csv_with_fallback()` automatically writes `metrics_<YYYYMMDD_HHMMSS>.csv` and records the exact filename in `manifest.json["artifacts"]["metrics_csv"]`.

---

## 3. `forecast.nc` (and Optional `forecast.zarr`) Schema

- **Dimensions:** `(init_time, lead_hours, lat, lon)`
- **Coordinates:**
  - `init_time` (`datetime64[ns]`)
  - `lead_hours` (`int32`, e.g. `6, 12, ..., 240`)
  - `valid_time(init_time, lead_hours)` (`datetime64[ns]`)
  - `lat` (ascending `-90..90`), `lon` (ascending `0..360`)
- **Data variables:** All 7 canonical variables stored as `float32` (`precip_6h_mm` is filled with `NaN` with a metadata note when unsupported).
- Pass `--zarr` to `linux_hpc/run_model.py` to also write `forecast.zarr` alongside `forecast.nc`.

---

## 4. `manifest.json` & Individual Plots

- `manifest.json` records `schema_version`, `model`, `variant`, `range_ddmmyy`, `init_times`, `lead_hours`, `stride_days`, `variables`, `precip_supported`, `domain`, `hyperparams`, `acc_note`, and `artifacts`.
- `plots/` inside the model run directory contains:
  - `timeseries.png` — Pred vs. ERA5 Truth global means across forecast steps.
  - `lead_metrics.png` — RMSE and MAE vs. `lead_hours` for all evaluated variables.
  - `spatial_step_final.png` — 3-column `Pred | Truth | Error` global spatial map for `temp_2m_C`, `msl_pressure_hPa`, `geopotential_500hPa_m2s2`, and `wind_10m_speed_ms`.
  - `interactive.html` — Offline interactive HTML plot with Smooth, Crop, and RMSE Highlight sliders.
