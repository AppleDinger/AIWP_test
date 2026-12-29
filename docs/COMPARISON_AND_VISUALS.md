# Gated Multi-Model Comparison & Rolling Animations (`common/compare_and_visualize.py`)

`common/compare_and_visualize.py` (also runnable on Windows via `windows_local/run_compare.py`) is intentionally kept separate from `linux_hpc/run_model.py` and enforces a strict **completeness and timestamp-alignment gate**.

---

## 1. Gating Rules

By default, `--models graphcast,fourcastnet,pangu` (also accepting `gc_topmodel` alias for `graphcast`) requires all three models to have valid `manifest.json` runs under `outputs/<model>/*/` that match:
1. Every requested `(init_time, lead_hours)` pair (`--range`, `--init-hour`, `--days`, `--stride-days`).
2. Compatible global spatial grid (`grid_deg` and `(n_lat, n_lon)`), unless `--regrid-to <deg>` is passed explicitly.

### Mismatch & Max-Overlap Diagnostics
If **any** model is missing or has mismatched timestamps/leads:
- The script **refuses to run** (exits with status `1` and writes no comparison visuals).
- Prints exact missing/extra `init_times` and `lead_hours` per model.
- Computes the **maximum overlapping `(init_time, lead_hours)` window** across the available runs and prints a copy-pasteable command (or `No overlapping (init_time, lead_hours) window found across required models.`).

---

## 2. Outputs (`outputs/comparison/<tag>/`)

- `comparison_metrics.csv` — Merged long-format metrics across all models (uses Windows `PermissionError` fallback if locked).
- `comparison_metrics_wide.csv` — Side-by-side table (`truth_mean`, `<model>_pred_mean`, `<model>_rmse`, `<model>_mae`, `<model>_bias`, `<model>_acc`).
- `comparison_summary.json` — Per-variable, per-model averages + `best_rmse_model`.
- `comparison_manifest.json` — Provenance pointing to exact source run directories.
- **Static visuals (all 7 canonical variables):**
  - `lead_rmse_mae_bias.png`, `scorecard.png`, `spatial_<var>_lead<H>h.png`, `comparison_interactive.html`.
- **Rolling animations (restricted to 1–2 selected variables via `--anim-vars`):**
  - Default: `--anim-vars temp_2m_C,geopotential_500hPa_m2s2`
  - Modes (`--anim-mode`): `rollout`, `init_series`, or `both`.
  - Saved as `.mp4` (when `ffmpeg` is in `PATH`) or `.gif` (via Pillow fallback).
