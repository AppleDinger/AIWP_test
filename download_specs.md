# Offline Download & Transfer Specification (`AIWP_test`)

Repository: [https://github.com/AppleDinger/AIWP_test](https://github.com/AppleDinger/AIWP_test)

All download scripts are **headless (terminal-only)** and support both **interactive terminal prompts** (default) and **`--non-interactive`** CLI flags.

---

## 1. Python 3.8 vs Portable Python on Air-Gapped HPC

- [`requirements.txt`](requirements.txt) is pinned for **Python 3.8** (`numpy<1.25`, `xarray<2023.8`, `pandas<2.1`, `scipy<1.11`, `matplotlib<3.8`, `jax==0.4.10`, `dm-haiku`, `onnxruntime-gpu<1.20`, `torch<2.5`).
  - Supports **GraphCast**, **Pangu-Weather ONNX**, **Pangu import**, **GRIB bridging**, and **3-model comparison/animations** natively on Python 3.8.
- **Note on FourCastNet (`earth2studio`):** NVIDIA `earth2studio` requires **Python >= 3.10**.
  - If you plan to run **FourCastNet** directly on HPC, select `--python-version 3.11 --with-portable-python` in `download_setup_bundle.py` (which uses [`requirements-py311.txt`](requirements-py311.txt) and bundles a standalone Linux Python with `_ctypes`, `libffi`, `ssl`, `pip`, and `earth2studio[fcn,pangu]`).

---

## 2. Stage 1 — Setup Bundle & Wheelhouse (`download_setup_bundle.py`)

Run on an internet-connected PC before transferring to the HPC:

```bash
# Interactive terminal prompts
python scripts/download_setup_bundle.py

# Non-interactive Python 3.8 offline wheelhouse + GraphCast checkpoints
python scripts/download_setup_bundle.py \
  --profile all \
  --target-os linux_x86_64 \
  --python-version 3.8 \
  --with-portable-python \
  --models 0 \
  --non-interactive
```

What gets downloaded:
- **`wheelhouse/*.whl`**: `pip`, `setuptools`, `wheel`, plus every dependency in `requirements.txt` (or `requirements-py311.txt`).
- **`python_portable.tar.gz`** *(when `--with-portable-python` is enabled)*: self-contained Linux CPython build containing `_ctypes`, `libffi`, `ssl`, `sqlite3`, and `pip`.
- **`outputs/gc_cache/`**: GraphCast `.npz` weights (`GraphCast`, `GraphCast_operational`, `GraphCast_small`), normalization stats, and sample NetCDF template.
- **`outputs/fcn_cache/` & `outputs/pangu_cache/`**: pre-cached Earth2Studio weights (when `earth2studio` is installed locally).

---

## 3. Stage 2 — ERA5 Data Download (`submit_cds_year.py`)

Supports `--years` (`all` = `2017-2026`, range `2017-2020`, or comma list), `--months` (`all` = `01-12`, range, or comma list), and `--profile` (`graphcast`, `fourcastnet`, `pangu`, `all`):

```bash
# Interactive (prompts for years, months, profile, and CDS API key in terminal if missing)
python scripts/submit_cds_year.py

# Non-interactive full 10-year 3-model superset (241 requests, 6 concurrent workers)
python scripts/submit_cds_year.py \
  --years 2017-2026 \
  --months all \
  --profile all \
  --workers 6 \
  --cds-key "<36-char-CDSAPI_KEY>" \
  --non-interactive
```

### `--profile all` ERA5 Superset Contents
- **Pressure levels (`datasets/pressure_levels/<YEAR>/era5_pressure_<YEAR>_<MM>.grib`):**
  - `0.25°`, 6-hourly (`00:00`, `06:00`, `12:00`, `18:00` UTC), **37 levels** (`1..1000` hPa)
  - Variables: `geopotential` (`z`), `relative_humidity` (`r`), `specific_humidity` (`q`), `temperature` (`t`), `u_component_of_wind` (`u`), `v_component_of_wind` (`v`), `vertical_velocity` (`w`)
- **Single levels (`datasets/single_levels/<YEAR>/era5_single_<YEAR>_<MM>.grib`):**
  - `0.25°`, **24-hourly** (`00:00..23:00` UTC) for exact 6-hour `total_precipitation_6hr` accumulation
  - Variables: `10m_u_component_of_wind`, `10m_v_component_of_wind`, `100m_u_component_of_wind`, `100m_v_component_of_wind`, `2m_dewpoint_temperature`, `2m_temperature`, `mean_sea_level_pressure`, `sea_surface_temperature`, `surface_pressure`, `total_precipitation`, `total_column_water_vapour`
- **Static (`datasets/era5_static_025.grib`):** `geopotential` (orography) and `land_sea_mask` at `0.25°`.

### Sequential Fallback (`download_era5_yearly.py`)
```bash
python scripts/download_era5_yearly.py --years 2024 --months 01,02 --profile all --non-interactive
```
