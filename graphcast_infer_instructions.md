# GraphCast Inference & Schema Bridge Instructions

Repository: [https://github.com/AppleDinger/AIWP_test](https://github.com/AppleDinger/AIWP_test)

This guide covers running the **2-day ERA5 download + `GraphCast_small` inference & Day-2 verification proof-of-concept (PoC)** on Google Colab free tier (T4 GPU) or Linux/WSL2, as well as the local GRIB schema bridge and HPC Zarr prep plan. For full CLI options across all model and evaluation scripts, see [`run_model.md`](run_model.md).

## Overview

- [`scripts/run_graphcast_poc.py`](scripts/run_graphcast_poc.py): Downloads 2 global days of `1.0°` ERA5 from CDS (hourly single levels for 6h `tp` lookback + 6-hourly `00/06/12/18` pressure levels; Day 1 input `[12:00, 18:00]` + Day 2 verification truth `[00:00, 06:00, 12:00, 18:00]`), runs DeepMind's official low-resolution checkpoint:
  `GraphCast_small - ERA5 1979-2015 - resolution 1.0 - pressure levels 13 - mesh 2to5 - precipitation input and output.npz`
  for 4 steps (`+24h`), prints per-step RMSE vs. Day 2 ERA5, and writes `outputs/graphcast_poc_pred.nc` and `outputs/graphcast_poc_t2m.png`.
- [`scripts/inspect_grib_schema.py`](scripts/inspect_grib_schema.py): Validates single-level and pressure-level ERA5 GRIB files (`xarray` + `cfgrib`), normalizes coordinate names/ordering, computes 6-hour `total_precipitation_6hr` from hourly `tp`, and checks `[t - 6h, t]` + lead-step alignment.
- [`scripts/test_graphcast_bridge.py`](scripts/test_graphcast_bridge.py): Offline smoke tests for the schema bridge.

## 1. Google Colab Free-Tier Run (2-Day Download + Prediction + Verification)

1. Open Google Colab and select **Runtime → Change runtime type → T4 GPU**.

2. **Cell 1 — Clone/open your repo and install dependencies:**

   ```bash
   !git clone https://github.com/AppleDinger/AIWP_test AIWP_test
   %cd AIWP_test
   !pip install -q --upgrade pip
   !pip install -q -r requirements.txt
   !pip install -q gcsfs dm-haiku "jax[cuda12]" git+https://github.com/google-deepmind/graphcast.git
   ```

   *(For CPU-only Linux, replace `"jax[cuda12]"` with `"jax[cpu]"`.)*

3. **Cell 2 — Configure CDS credentials in Colab (without hardcoding in git):**

   ```python
   import os
   from pathlib import Path

   # Paste your CDS URL and personal access token from https://cds.climate.copernicus.eu/
   cdsapirc = """url: https://cds.climate.copernicus.eu/api
   key: YOUR_CDS_API_KEY
   """
   p = Path.home() / ".cdsapirc"
   p.write_text(cdsapirc)
   os.chmod(p, 0o600)
   ```

   Ensure you have accepted the dataset terms on the CDS portal for:
   - `reanalysis-era5-single-levels`
   - `reanalysis-era5-pressure-levels`

4. **Cell 3 — Run the 2-day download + GraphCast prediction + Day-2 verification:**

   ```bash
   !python scripts/run_graphcast_poc.py --year 2024 --month 01 --day1 01 --day2 02 --steps 4
   ```

   *(To test without CDS credentials using DeepMind's sample NetCDF, pass `--sample-only`: `python scripts/run_graphcast_poc.py --sample-only --steps 4`. To pass pre-downloaded GRIBs directly without contacting CDS, use `--single-grib` and `--press-grib`. For air-gapped HPC setups, see [download_specs.md](download_specs.md) and `scripts/download_setup_bundle.py`.)*

5. **Cell 4 — Display the 3-panel verification plot (`Predicted` vs. `ERA5 Truth` vs. `Error`):**

   ```python
   from IPython.display import Image, display
   display(Image("outputs/graphcast_poc_t2m.png"))
   ```

## 2. Offline Smoke Test & Schema Validation (Local PC, Windows `cmd`)

```cmd
python -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
pytest -q scripts\test_graphcast_bridge.py
```

Expected: `4 passed` (verifies ascending `lat`/`lon`/`level`, 13 pressure levels `50..1000` hPa, 6-hour `tp` accumulation, 2-day 6-step window, 6-hourly pressure + hourly single alignment, and rejection of incomplete pressure levels).

To inspect/bridge a downloaded GRIB pair directly:

```cmd
python scripts\inspect_grib_schema.py --single datasets\single_levels\era5_single_2024.grib --pressure datasets\pressure_levels\2024\era5_pressure_2024_01.grib --target-deg 1.0 --out-nc outputs\bridged_sample_1deg.nc
```

## 3. Pass / Fail Criteria

- **Pass:**
  - 2-day GRIB validation prints `[PASS]` with 13 pressure levels (`50..1000`), ascending `lat`/`lon`/`level`, finite values, and valid `total_precipitation_6hr`.
  - `run_graphcast_poc.py` completes 4 steps (`+24h`) without OOM or NaNs, prints `+06h`–`+24h` RMSE for `t2m`, `msl`, and `z500`, and writes `outputs/graphcast_poc_pred.nc` and `outputs/graphcast_poc_t2m.png`.
- **Fail:** Non-finite values, missing pressure levels, or OOM.

## 4. HPC Zarr Merge & Training-Prep Plan

Keep `datasets/single_levels/` and `datasets/pressure_levels/` as an **immutable raw archive**. When building `datasets/zarr/era5_graphcast.zarr` on HPC:

1. Open GRIBs with `backend_kwargs={"indexpath": ""}` to avoid parallel `.idx` file collisions.
2. Pressure-level GRIBs are already downloaded at 6-hourly timestamps (`00:00`, `06:00`, `12:00`, `18:00`); subsample instantaneous single-level variables to the same 6-hourly timestamps.
3. Compute `total_precipitation_6hr` as the rolling sum of hourly `tp` over `(t - 5h .. t]` *before* subsampling, carrying over `19:00`–`23:00` from the previous month for `00:00` on day 1.
4. Ensure ascending `lat` (`-90..90`), `lon` (`0..360`), `level` (`50..1000`), and `time`.
5. Append month-by-month along `time` (`mode="a", append_dim="time"`), and normalize on-the-fly during training rather than overwriting raw units in Zarr.
6. Fetch `geopotential` (surface) and `land_sea_mask` once as static fields, and compute `toa_incident_solar_radiation` analytically.

## 5. NOAA Reference Note

NOAA datasets (such as **GFS/GDAS** via NOMADS or AWS Open Data `noaa-gfs-bdp-pds`, and **NCEI** archives) can be used later for operational initialization or independent evaluation/benchmarking when ERA5 lags. Keep unit conversions explicit when comparing (e.g., GFS geopotential height `gh` in gpm vs. ERA5 geopotential `z` in $\text{m}^2/\text{s}^2 = \text{gh} \times 9.80665$).

## 6. Common Failure Modes

- **OOM on Colab/local GPU:** Use `GraphCast_small` (`1.0°`, 13 levels, `gradient_checkpointing=True`), not the `0.25°` 37-level model.
- **Coordinate/level order mismatches:** Raw ERA5 GRIBs often have descending `latitude` (`90..-90`) and descending `isobaricInhPa` (`1000..50`); `inspect_grib_schema.py` normalizes both.
- **`.idx` sidecar collisions:** Parallel `cfgrib` readers without `indexpath=""` corrupt shared `.idx` files.
- **Late-2026 ERA5 gaps:** Recent 2026 months may be partial or delayed; stop Zarr appends at the last complete month.
