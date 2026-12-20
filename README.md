# NCPOR Goa Onboarding — ERA5 & GraphCast Notes

Onboarding workspace for exploring an ERA5 GRIB dataset over India and understanding the constraints around running a base GraphCast model (no fine-tuning).

## Current Dataset
- **Source:** ERA5 GRIB (2017–2026, 6-hourly steps: 00, 06, 12, 18 UTC)
- **Region:** India bounding box
- **Parameters:** 100 m wind components (`u`/`v`) and 2 m temperature (`2t`) *(humidity was not included in this download)*

## Hardware Reality Check
- **Local PC:** RTX 4060 (8 GB VRAM), 16 GB RAM — used for GRIB auditing, basic plots, and learning ML data hygiene.
- **Base GraphCast inference:** Expects a global grid, full configured surface/pressure-level/forcing variables, and high-VRAM GPU compute (e.g., an NCPOR GPU workstation/node or an approved high-memory Colab runtime), so the current India-only file cannot be fed directly into base weights.

## Repo Layout
- `audit_grib.py` — basic metadata, time-step gap, NaN/range, and first-step plot check
- `requirements.txt` — minimal Python dependencies for auditing and plotting
- `data/` — local GRIB/NetCDF files (gitignored)
- `outputs/` — audit summaries and plots (gitignored)
- `checkpoints/` — model weights if downloaded later (gitignored)

## Setup & First Run (Windows: `cmd` default, Bash support)
Use `python` (not `python3`) on Windows.

### 1. Command Prompt (`cmd` — default terminal)
```cmd
python -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python audit_grib.py