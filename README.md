# ERA5 India and GraphCast Workspace

This workspace audits a regional ERA5 GRIB dataset, converts it to NetCDF,
creates basic temperature and wind plots, and assesses whether the data is
compatible with base GraphCast inference.

## Dataset summary

- **GRIB source:** `data/acb7bd6ab1dbb9c62654059fb2651c10.grib`
- **Time coverage:** 2017-01-01 00:00 UTC through 2026-12-15 12:00 UTC
- **Cadence:** 6-hourly, 14,543 timestamps
- **Region:** latitude 6.25-39.25 N, longitude 64.50-98.75 E
- **Grid:** 0.25 degree latitude by 0.25 degree longitude
- **Variables:** `t2m` (2 m temperature), `u100` and `v100` (100 m wind components)

The source file is roughly 1.6 GB. It has no missing timestamps at the 6-hour
cadence and no NaNs or infinities in the first timestep's three variables.

## GraphCast readiness

The current India-only ERA5 subset is **not ready** for base GraphCast inference.
Base GraphCast requires:

- global spatial coverage;
- pressure-level variables and a vertical coordinate;
- surface variables such as `u10`, `v10`, `msl`, and `tp`;
- required static and forcing fields;
- JAX, JAXlib, dm-haiku, and GraphCast packages.

The regional dataset contains only `t2m`, `u100`, and `v100`. A complete global
ERA5 variable set and local GraphCast runtime would be required before inference
can be attempted.

## Setup

Run all commands from the repository root.

```cmd
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

PowerShell users can activate the environment with:

```powershell
.venv\Scripts\Activate.ps1
```

## Scripts and workflow

### 1. Convert and audit the GRIB file

```cmd
python scripts\ingest_grib.py
```

This opens the configured GRIB file with `cfgrib`, writes a NetCDF copy, normalizes
latitude and longitude coordinate names, sorts latitude in ascending order, and
writes an ingest audit.

Outputs:

- `outputs/era5_india_ingested.nc`
- `outputs/ingest_report.txt`

### 2. Plot 2 m temperature

```cmd
python scripts\plot_temp.py
```

Plots the first timestep of `t2m`, converts Kelvin to degrees Celsius for the
plot only, and writes `outputs/temp_2m.png`.

### 3. Plot 100 m wind speed

```cmd
python scripts\plot_wind_speed.py
```

Combines `u100` and `v100` for the first timestep and writes
`outputs/wind_speed_100m.png`.

### 4. GraphCast inference

```cmd
python scripts\run_graphcast_infer.py
```

`run_graphcast_infer.py` is currently a placeholder and has no implementation.
It will require a compatible global ERA5 input, GraphCast weights, and the
GraphCast JAX runtime before this command can perform inference.

## Generated outputs

- `outputs/era5_india_ingested.nc` - cleaned and compressed NetCDF copy
- `outputs/era5_india_sample.nc` - existing sample NetCDF dataset
- `outputs/ingest_report.txt` - ingest dimensions, variables, time coverage,
  ranges, NaN/infinity checks, and duplicate-timestamp audit
- `outputs/grib_inspection.json` - machine-readable GRIB structure and
  GraphCast-readiness assessment
- `outputs/grib_gap_report.md` - human-readable GraphCast compatibility report
- `outputs/temp_2m.png` - first-timestep 2 m temperature plot
- `outputs/wind_speed_100m.png` - first-timestep 100 m wind-speed plot

## Repository layout

```text
data/
  acb7bd6ab1dbb...grib
  acb7bd6ab1dbb...grib.5b7b6.idx
scripts/
  ingest_grib.py
  inspect_grib.py
  plot_temp.py
  plot_wind_speed.py
  run_graphcast_infer.py
outputs/
configs/
  onboarding.yaml
requirements.txt
README.md
```
