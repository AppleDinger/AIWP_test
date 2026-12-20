# Requirements

## Phase 1 — Inspection & Gap Contract

- **REQ-INS-01**: Inspect the local `.venv` Python environment (`xarray`, `cfgrib`, `eccodes`, `netCDF4`, `PyYAML`, `numpy`, `pandas`, and absence of `jax`/`graphcast`) and record exact versions.
- **REQ-INS-02**: Inspect `data/acb7bd6ab1dbb9c62654059fb2651c10.grib` via `cfgrib`/`eccodes` to extract exact dimensions, coordinate bounds/steps, time range, and variable metadata.
- **REQ-GAP-01**: Produce a concrete schema & coverage gap report comparing the India-only GRIB (`t2m`, `u100`, `v100`, regional lat/lon) against base GraphCast requirements (global grid, pressure-level + surface + static/forcing variables, JAX/GraphCast runtime, checkpoint weights).

## Phase 2 — Config, Tooling & Guarded Handoff

- **REQ-CFG-01**: Provide `configs/onboarding.yaml` capturing dataset paths, expected GraphCast contract fields, and `TODO (verify with professor/NCPOR)` placeholders for unverified cluster/checkpoint details.
- **REQ-TOOL-01**: Implement `scripts/inspect_grib.py` to inspect any GRIB file, emit a non-sensitive JSON/Markdown gap summary under `outputs/`, and exit cleanly.
- **REQ-NC-01**: Implement `scripts/convert_grib_to_nc.py` to export a bounded time-slice (defaulting to a small onboarding window to stay within 16 GB RAM) to standardized CF-compliant NetCDF under `outputs/` (or configured path) with metadata attributes.
- **REQ-HND-01**: Implement `scripts/run_graphcast_infer.py` as a guarded handoff CLI that validates local prerequisites (`jax`, `graphcast`, checkpoint path, and input NetCDF schema/coverage) and **refuses/exits non-zero with an actionable blocker report** when schema gaps or missing runtime/checkpoint dependencies are detected, rather than attempting an invalid or OOM local run.
- **REQ-GIT-01**: Maintain strict Git hygiene — `data/`, `outputs/`, `checkpoints/`, `*.nc`, `*.grib`, `*.grib2`, `.env`, `__pycache__/`, and `.venv/` remain untracked/ignored per `.gitignore`.

## Phase 3 — NCPOR GPU Handoff (External Target)

- **REQ-GPU-01**: Transfer/stage complete global ERA5 inputs matching base GraphCast schema on the NCPOR GPU node (`TODO (verify with professor/NCPOR)`).
- **REQ-GPU-02**: Verify pretrained base GraphCast checkpoint path, JAX/CUDA environment, and `eval_steps=1` single-step rollout on NCPOR GPU (`TODO (verify with professor/NCPOR)`).
