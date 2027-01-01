# External Pangu-Weather Handoff & Standardization Guide

If you or a teammate run **Pangu-Weather** separately on another machine and have NetCDF (`.nc`) predictions, upload them to `/content` or Google Drive and use `colab/run_model.py --model pangu --import-path <file_or_dir>` to validate, evaluate against ERA5 truth, and register the run under `<out_dir>/pangu/` for gated 3-model comparison.

---

## 1. Accepted Input NetCDF Formats

`common/backends/pangu_importer.py` supports:
1. **Multi-init NetCDF:** Dimensions `('init_time', 'lead_hours', 'lat', 'lon')`
2. **Single-init NetCDF:** Dimensions `('time', 'lat', 'lon')` with optional global attribute `init_time` (ISO format, e.g. `"2024-01-03T00:00:00"`).

### Recognized Variable Names
- 2m temperature (`temp_2m_C`, `2m_temperature`, or `t2m` in K or °C)
- Mean sea-level pressure (`msl_pressure_hPa`, `mean_sea_level_pressure`, `msl`, or `mslp` in Pa or hPa)
- 500 hPa geopotential (`geopotential_500hPa_m2s2`, `z500`, or `geopotential`/`z` with `level=500`)
- 10m wind speed (`wind_10m_speed_ms`, or `u10`/`v10` components)
- 850 hPa temperature (`temp_850hPa_C`, `t850`, or `temperature`/`t` with `level=850`)
- 850 hPa wind speed (`wind_850hPa_speed_ms`, or `u`/`v` with `level=850`)

Coordinates (`latitude`/`longitude`, descending `lat`, `-180..180` `lon`) are automatically normalized to ascending `lat (-90..90)` and `lon (0..360)`.

---

## 2. Import Command (Colab Cell)

```bash
!python colab/run_model.py \
  --model pangu \
  --variant pangu24_6 \
  --import-path /content/drive/MyDrive/AIWP_data/pangu_outputs_nc \
  --range 010124-210124 \
  --init-hour 00 \
  --days 10 \
  --stride-days 10 \
  --datasets-dir /content/AIWP_data/datasets \
  --out-dir /content/AIWP_data/outputs \
  --non-interactive
```

This creates `<out_dir>/pangu/<run_id>/` with `metrics.csv`, `summary.json`, `forecast.nc`, `manifest.json`, and `plots/` (`precip_6h_mm` written as `NA`, `acc` as `NaN`).
