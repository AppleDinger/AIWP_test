# NCPOR Goa AIWP Onboarding

Reproducible inspection, schema/gap auditing, bounded NetCDF export, and guarded inference-handoff tooling for a single base GraphCast prediction (`eval_steps=1`, no fine-tuning).

## Planning & Contracts

See [.planning/](.planning/):
- [.planning/PROJECT.md](.planning/PROJECT.md) — Scope, base-model-only rule, local vs. NCPOR GPU hardware split
- [.planning/REQUIREMENTS.md](.planning/REQUIREMENTS.md) — Requirement IDs (`REQ-*`)
- [.planning/ROADMAP.md](.planning/ROADMAP.md) — Phase 1–3 breakdown
- [.planning/STATE.md](.planning/STATE.md) — Current state, observed blockers, and NCPOR `TODO`s

## Quickstart (in active `.venv`)

```powershell
# 1. Inspect GRIB metadata and write schema/gap report to outputs/
.\.venv\Scripts\python.exe scripts\inspect_grib.py --config configs\onboarding.yaml

# 2. Export a bounded 4-step (24h) India-subset NetCDF sample to outputs/
.\.venv\Scripts\python.exe scripts\convert_grib_to_nc.py --config configs\onboarding.yaml --num-steps 4

# 3. Run guarded GraphCast handoff preflight (expected to report blockers locally)
.\.venv\Scripts\python.exe scripts\run_graphcast_infer.py --config configs\onboarding.yaml --eval-steps 1
```
