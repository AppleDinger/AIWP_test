# Pangu-Weather Handoff & Import Guide

If a collaborator runs **Pangu-Weather** separately and shares the forecast NetCDF file(s), import and standardize them into `outputs/pangu/` with:

```bash
python scripts/run_model.py \
  --model pangu \
  --variant pangu24_6 \
  --import-path /path/to/pangu_forecasts \
  --range 010124-310124 \
  --init-hour 00 \
  --days 10 \
  --stride-days 10 \
  --non-interactive
```

---

## Accepted External NetCDF Formats

`scripts/backends/pangu_importer.py` automatically normalizes coordinates (`latitude`→`lat` sorted `-90..90`, `longitude`→`lon` wrapped `0..360`, `isobaricInhPa`→`level`) and unit conversions (`K`→`degC`, `Pa`→`hPa`), and accepts either:

1. **Multi-init NetCDF (recommended):**
   - Dimensions: `(init_time, lead_hours, lat, lon)` (or `(init_time, lead_hours, level, lat, lon)`).
2. **Single-init NetCDF(s):**
   - Dimensions: `(time, lat, lon)` (with optional `init_time` NetCDF attribute; if omitted, `init_time` is inferred as `time[0] - 6h`).

### Recognized Variable Names
- Temperature 2m: `temp_2m_C`, `2m_temperature`, or `t2m`
- MSL pressure: `msl_pressure_hPa`, `mean_sea_level_pressure`, `msl`, or `mslp`
- 500 hPa geopotential: `geopotential_500hPa_m2s2`, `z500`, or 3D `geopotential`/`z` with `level=500`
- 10m wind speed: `wind_10m_speed_ms`, `wind10m_ms`, or `u10`/`v10` (`10m_u_component_of_wind`/`10m_v_component_of_wind`)
- 850 hPa temperature: `temp_850hPa_C`, `t850_C`, `t850`, or 3D `temperature`/`t` with `level=850`
- 850 hPa wind speed: `wind_850hPa_speed_ms`, `wind850_ms`, or 3D `u`/`v` with `level=850`
- Precipitation (`precip_6h_mm`): **not predicted by Pangu**—automatically written as `NA` in CSV and `NaN` in `forecast.nc`.

When ERA5 GRIBs are present in `--datasets-dir`, the importer evaluates Pangu predictions against ERA5 truth and generates the full `metrics.csv`, `summary.json`, `forecast.nc`, `manifest.json`, and `plots/`.
