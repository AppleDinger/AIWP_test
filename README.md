# 3-Model AI Weather Comparison (`AIWP_test`)

Repository: [https://github.com/AppleDinger/AIWP_test](https://github.com/AppleDinger/AIWP_test)

Headless, air-gapped HPC pipeline for downloading ERA5 data (`2017–2026`), running **GraphCast**, **FourCastNet**, and **Pangu-Weather** through a single unified CLI (`scripts/run_model.py`), and generating strictly gated 3-model comparisons and rolling animations (`scripts/compare_and_visualize.py`).

---

## Fool-Proof 4-Step Workflow

### Step 1 — Build Offline Bundle (On Internet PC)
```bash
python scripts/download_setup_bundle.py
```
- Interactive terminal prompts select profile (`all`), target OS (`linux_x86_64`), Python (`3.8` or `3.11` portable), standalone portable Linux Python (bundles `_ctypes`, `libffi`, `ssl`, `pip`), `wheelhouse/*.whl` (including `pip`, `setuptools`, `wheel`), and GraphCast/FourCastNet/Pangu weights.
- Transfer the repository (including `wheelhouse/`, `outputs/`, and optional `python_portable.tar.gz`) to the HPC.

### Step 2 — Install Offline on HPC (No `pip` Internet Required)
```bash
bash setup_hpc_offline.sh
source .venv/bin/activate
```
- Works even if the HPC lacks network `pip` or system `pip` (bootstraps offline from `wheelhouse/`). See [`hpc_instructions.md`](hpc_instructions.md).

### Step 3 — Download ERA5 Data (Interactive or `--non-interactive`)
```bash
python scripts/submit_cds_year.py
```
- Prompts in the terminal for **years** (`all` = `2017-2026`), **months** (`all` = `01-12`), **profile** (`all` superset covers GraphCast 37L + FourCastNet + Pangu), and **CDS API key** if missing.

### Step 4 — Run One Model at a Time, Then Compare
```bash
# Run one model at a time (interactive terminal prompts, or pass --non-interactive flags)
python scripts/run_model.py

# Or import your friend's Pangu NetCDF outputs into outputs/pangu/
python scripts/run_model.py --model pangu --import-path /path/to/pangu_nc --range 010124-310124 --days 10 --non-interactive

# Gated 3-model comparison + scorecard + rolling animations (refuses unless all 3 models match!)
python scripts/compare_and_visualize.py
```

---

## Documentation Index

- [`download_specs.md`](download_specs.md) — Setup bundle, Python 3.8 vs portable Python 3.11, `wheelhouse/`, and CDS ERA5 downloader CLI.
- [`hpc_instructions.md`](hpc_instructions.md) — Offline HPC installation (`setup_hpc_offline.sh`), Slurm batch jobs, and multi-GPU execution.
- [`docs/MODEL_RUNNER_GUIDE.md`](docs/MODEL_RUNNER_GUIDE.md) — Detailed terminal prompts, CLI flags, variants, and hyperparameters for `scripts/run_model.py`.
- [`docs/OUTPUT_AND_CSV_SCHEMA.md`](docs/OUTPUT_AND_CSV_SCHEMA.md) — Canonical variables, `metrics.csv`, `forecast.nc`, `manifest.json`, `acc=NaN`, and `precip_6h_mm=NA` rules.
- [`docs/PANGU_HANDOFF_GUIDE.md`](docs/PANGU_HANDOFF_GUIDE.md) — Guide for importing and validating external Pangu-Weather NetCDF outputs.
- [`docs/COMPARISON_AND_VISUALS.md`](docs/COMPARISON_AND_VISUALS.md) — Gating rules, max-overlap diagnostics, wide/long CSVs, scorecards, and rolling animations.

---

## Project Structure

```text
requirements.txt                    # Python 3.8 compatible offline wheelhouse requirements
requirements-py311.txt              # Optional Python 3.11+ requirements (with Earth2Studio)
setup_hpc_offline.sh                # 1-command air-gapped HPC installer (bootstraps pip offline)
scripts/
  download_common.py                # Shared profiles, terminal prompt helpers, CDS credential resolver
  download_setup_bundle.py          # Wheelhouse, portable Python, and model weights/stats downloader
  submit_cds_year.py                # Concurrent multi-year/multi-month CDS ERA5 downloader
  download_era5_yearly.py           # Sequential ERA5 downloader fallback
  hourly_to_six_hourly.py           # Optional hourly -> 6-hourly GRIB subsampler
  inspect_grib_schema.py            # GRIB-to-canonical schema validator (13L & 37L)
  track_era5.py                     # Terminal tracker for downloaded & transferred months
  run_model.py                      # Unified single-model runner (graphcast | fourcastnet | pangu)
  compare_and_visualize.py          # Strictly gated 3-model comparison & animation script
  backends/                         # Internal model adapters, ERA5 loader, Pangu importer, metrics I/O
docs/                               # Detailed CLI, schema, Pangu handoff, and comparison specs
```
