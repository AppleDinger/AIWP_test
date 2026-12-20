# NCPOR Goa AIWP Onboarding — Project Contract

## Overview

This repository prepares reproducible data-inspection, schema-audit, NetCDF conversion, and inference-handoff tooling for **one base GraphCast prediction** (`eval_steps=1`, no fine-tuning) as part of NCPOR Goa AIWP onboarding.

## Scope & Rules

1. **Base Model Only**: No fine-tuning, retraining, or custom weight modification. Target is a single forward rollout (`eval_steps=1`) of the pretrained base GraphCast model.
2. **Hardware Split**:
   - **Local Workstation (RTX 4060, 8 GB VRAM, 16 GB RAM, Windows)**: Used exclusively for GRIB inspection, schema/coverage gap auditing, small-window NetCDF export, and unit/smoke checks. Full global 0.25° base GraphCast inference is **out of scope** locally due to VRAM/RAM limits and missing JAX/GraphCast stack.
   - **NCPOR GPU Node**: Target environment for executing the 1-step (`eval_steps=1`) base GraphCast rollout once full-schema input data, checkpoint weights, and runtime environment are verified (`TODO (verify with professor/NCPOR)`).
3. **Source of Truth**: All reports, schemas, and gap audits are derived strictly from repository files, `.venv` packages, and actual GRIB/NetCDF tool outputs.

## Non-Goals

- Running a full global 0.25° GraphCast rollout on the local 8 GB RTX 4060.
- Fine-tuning, training, or modifying GraphCast weights.
- Fabricating missing GraphCast atmospheric/surface/static variables, checkpoints, or undocumented CLI flags.
- Committing raw GRIBs, NetCDF exports, checkpoints, or `.venv/` to Git.

## Current Dataset Summary (Observed)

- **File**: `data/acb7bd6ab1dbb9c62654059fb2651c10.grib` (~1.61 GB, ignored by `.gitignore`)
- **Format**: GRIB1 (`ecmf`, `CF-1.7`)
- **Coverage**: India-only regional subset — `latitude: 39.25` to `6.25` (133 pts, 0.25°), `longitude: 64.5` to `98.75` (138 pts, 0.25°)
- **Time**: `2017-01-01T00:00:00` to `2026-12-15T12:00:00` (14,543 steps, 6-hourly)
- **Variables**: `t2m` (2 m temperature, K), `u100` (100 m U wind, m s⁻¹), `v100` (100 m V wind, m s⁻¹)
