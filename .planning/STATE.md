# Project State

- **Current Phase**: Phase 2 (Implementation & Verification)
- **Active Environment**: `C:\Users\ramhm\Desktop\Ram_imp\AIWP_test\.venv` (Python + `xarray 2026.12.0`, `cfgrib 0.9.15.1`, `eccodes 2.50.1`, `netCDF4 1.7.6`, `PyYAML 6.0.5`, `numpy 2.5.5`, `pandas 3.1.2`)
- **Dataset Located**: `data/acb7bd6ab1dbb9c62654059fb2651c10.grib` (1.61 GB, already in `data/`, ignored by `.gitignore`)
- **Key Blockers for Base GraphCast**:
  1. **Spatial coverage**: India-only subset (`6.25°N–39.25°N`, `64.5°E–98.75°E`), not global (`-90°..90°`, `0°..360°`).
  2. **Variable & vertical level coverage**: Only 3 surface/100m variables (`t2m`, `u100`, `v100`); missing pressure-level fields (e.g., `z`, `u`, `v`, `t`, `q`, `w` across 37 or 13 levels), surface fields (`msl`, `u10`, `v10`, `tp`), and static/forcing fields (`lsm`, `z` surface geopotential, `toa_incident_solar_radiation`).
  3. **Runtime & weights**: `jax`, `jaxlib`, `dm-haiku`, `graphcast`, and pretrained checkpoint weights are not installed/present locally.
  4. **Local hardware**: RTX 4060 (8 GB VRAM) / 16 GB RAM cannot run a full 0.25° global GraphCast rollout.
- **Unverified Cluster Details**: `TODO (verify with professor/NCPOR)` — GPU node partition/module load, GraphCast checkpoint location, global ERA5 data path, and exact container/conda env on NCPOR.
