# Roadmap

## Phase 1: Inspection & Gap Contract (Local)
- **Goal**: Map repository layout, verify `.gitignore` safety for `data/`, audit `.venv` packages, inspect the root/data GRIB header, and document concrete blockers for base GraphCast.
- **Deliverables**:
  - `.planning/PROJECT.md`, `.planning/REQUIREMENTS.md`, `.planning/ROADMAP.md`, `.planning/STATE.md`
  - Verified `.gitignore` behavior for `data/acb7bd6ab1dbb9c62654059fb2651c10.grib`

## Phase 2: Config, Prep Tooling & Guarded Handoff CLI (Local)
- **Goal**: Implement reproducible inspection, gap-auditing, bounded NetCDF conversion, and a guarded GPU handoff CLI against `configs/onboarding.yaml`.
- **Deliverables**:
  - `configs/onboarding.yaml`
  - `scripts/inspect_grib.py`
  - `scripts/convert_grib_to_nc.py`
  - `scripts/run_graphcast_infer.py`
  - Non-sensitive verification outputs in `outputs/` (gitignored)
  - Concise `README.md` pointing to `.planning/` and quickstart commands

## Phase 3: NCPOR GPU 1-Step (`eval_steps=1`) Verification (NCPOR Cluster)
- **Goal**: Execute ONE base GraphCast forward prediction (`eval_steps=1`) on an NCPOR GPU node using verified global ERA5 inputs and official pretrained weights.
- **Status**: Blocked on external cluster/data/checkpoint provisioning (`TODO (verify with professor/NCPOR)`).
