# Running Models, Evaluation & Utilities (`AIWP_test`)

Repository: [https://github.com/AppleDinger/AIWP_test](https://github.com/AppleDinger/AIWP_test)

This guide covers running schema validation, the `GraphCast_small` PoC, the multi-window evaluation study, and the GRIB subsampling utility. For downloading wheels, models, and ERA5 data, see [`download_specs.md`](download_specs.md). For Google Colab setup and Zarr training prep, see [`graphcast_infer_instructions.md`](graphcast_infer_instructions.md).

---

## Prerequisites

Activate the virtual environment from the repository root:

Windows (`cmd`):
```cmd
.venv\Scripts\activate.bat
```

Linux / HPC (`bash`):
```bash
source .venv/bin/activate
```

---

## 1. Offline Tests (`pytest`)

Run all offline unit and GRIB schema-bridge tests:

Windows (`cmd`) / Linux (`bash`):
```cmd
pytest -q
```

Expected: `5 passed` (`scripts/test_graphcast_bridge.py`).

---

## 2. Subsample Existing Hourly GRIBs to 6-Hourly (Optional One-Off Utility)

New downloads from `submit_cds_year.py` and `download_era5_yearly.py` already fetch **6-hourly** (`00:00`, `06:00`, `12:00`, `18:00` UTC) for both single and pressure levels. If you already have older **hourly** `.grib` files on disk, use `scripts/hourly_to_six_hourly.py` to shrink them by ~6× without re-downloading:

Windows (`cmd`):
```cmd
:: Safe mode (writes *_6h.grib alongside originals)
python scripts\hourly_to_six_hourly.py PATH\TO\era5_pressure_2017_01.grib PATH\TO\era5_single_2017_01.grib

:: In-place atomic replacement (also supports --dir <folder>)
python scripts\hourly_to_six_hourly.py --in-place PATH\TO\era5_pressure_2017_01.grib PATH\TO\era5_single_2017_01.grib
```

- **Precipitation (`tp`) note:** By default, all variables (including `tp`) are subsampled to `00/06/12/18` UTC (fine for `GraphCast_operational` inputs since `tp` is output-only). Pass `--keep-tp-hourly` on single-level GRIBs if you want to retain hourly `tp` for exact 6-hour accumulation (`GraphCast_small` / `tp6h_mm` evaluation).
- Already 6-hourly files are detected and skipped automatically.

---

## 3. Validate & Bridge a GRIB Pair (`inspect_grib_schema.py`)

Validates variable names, ascending `lat`/`lon`/`level` (`50..1000` hPa), non-finite values, and 6-hour precipitation accumulation, and optionally exports a GraphCast-ready NetCDF slice:

Windows (`cmd`):
```cmd
python scripts\inspect_grib_schema.py --single datasets\single_levels\era5_single_2024.grib --pressure datasets\pressure_levels\2024\era5_pressure_2024_01.grib --target-deg 1.0 --out-nc outputs\bridged_sample_1deg.nc
```

Flags:
- `--init-time <ISO>`: Specific initialization timestamp `t` (default: latest common timestep).
- `--target-deg <float>`: Optional linear regridding (e.g. `1.0` for `GraphCast_small`).
- `--out-nc <path>`: Optional NetCDF output path.

---

## 4. Single-Case PoC (`run_graphcast_poc.py`)

Runs `GraphCast_small` (`1.0°`, 13 levels) for `+24h` (`4` steps of `6h`) using the 2-day demo GRIBs, prints per-step RMSE (`t2m`, `msl`, `z500`), and saves `outputs/graphcast_poc_pred.nc` and `outputs/graphcast_poc_t2m.png`:

Windows (`cmd`) / Linux (`bash`):
```cmd
:: Reuse cached 2-day GRIBs in outputs/gc_cache/era5_2day/ (or download from CDS if missing)
python scripts\run_graphcast_poc.py --year 2024 --month 01 --day1 01 --day2 02 --steps 4

:: Use specific local GRIBs without contacting CDS
python scripts\run_graphcast_poc.py --single-grib <path_to_single.grib> --press-grib <path_to_pressure.grib> --steps 4

:: Run offline using DeepMind's sample NetCDF template only
python scripts\run_graphcast_poc.py --sample-only --steps 4
```

---

## 5. Multi-Window Evaluation Study (`run_eval_study.py`)

Evaluates GraphCast predictions vs. ERA5 truth across any `ddmmyy-ddmmyy` date range:

1. **Pre-flight file check (verify all GRIBs, checkpoint, and stats exist before running):**
   ```bash
   python scripts/run_eval_study.py --range 010117-311217 --days 10 --model operational --check-only
   ```

2. **Interactive GUI / Terminal launcher:**
   ```bash
   python scripts/run_eval_study.py            # GUI when display available, else terminal
   python scripts/run_eval_study.py --no-gui   # Terminal prompts (recommended on HPC)
   ```

3. **Non-interactive CLI / Slurm execution:**
   ```bash
   # High-res GraphCast_operational (0.25 deg) on GPU
   python scripts/run_eval_study.py --range 010117-311217 --days 10 --model operational --batch-size 2

   # Low-VRAM GraphCast_small (1.0 deg) with custom 5-day stride
   python scripts/run_eval_study.py --range 010117-310117 --days 5 --stride-days 5 --model small

   # Multi-node Slurm array sharding (e.g. worker 0 of 4)
   python scripts/run_eval_study.py --range 010117-311217 --days 10 --model operational --batch-size 2 --num-shards 4 --shard-id 0
   ```

### Evaluation Outputs (`outputs/`)
- `eval_study_<range>_results.csv` — per-step `rmse`, `mae`, `bias`, `pred_mean`, `truth_mean` for `t2m_C`, `msl_hPa`, `z500`, `wind10m_ms`, `tp6h_mm`
- `eval_study_<range>_summary.json` — aggregated metrics per variable
- `eval_study_<range>_timeseries.png` — static Prediction vs. ERA5 Truth plot
- `eval_study_<range>_map.png` — 3×3 spatial map (`Pred` | `Truth` | `Error`) for `t2m`, `msl`, and `z500`
- `eval_study_<range>_interactive.html` — self-contained offline HTML plot with Smooth, Crop, and RMSE Highlight sliders
