# Gated Multi-Model Comparison & Rolling Animations (`scripts/compare_and_visualize.py`)

`scripts/compare_and_visualize.py` is intentionally kept separate from `run_model.py` and enforces a strict **completeness and timestamp-alignment gate**.

---

## 1. Gating Rules

By default, `--models graphcast,fourcastnet,pangu` requires all three models to have valid `manifest.json` runs under `outputs/<model>/*/` that match:
1. Every requested `(init_time, lead_hours)` pair (`--range`, `--init-hour`, `--days`, `--stride-days`).
2. Compatible spatial grid (`grid_deg` and `(n_lat, n_lon)`), unless `--regrid-to <deg>` is passed explicitly.

### Mismatch & Max-Overlap Diagnostics
If **any** model is missing or has mismatched timestamps/leads:
- The script **refuses to run** (exits with status `1` and writes no comparison visuals).
- Prints exact missing/extra `init_times` and `lead_hours` per model.
- Computes the **maximum overlapping `(init_time, lead_hours)` window** across the available runs:
  - If an overlap exists, prints the overlap span and a copy-pasteable `compare_and_visualize.py` command for that max overlap.
  - If none exists (or a required model has 0 runs), prints `No overlapping (init_time, lead_hours) window found across required models.`

---

## 2. Outputs (`outputs/comparison/<tag>/`)

- `comparison_metrics.csv` — Merged long-format metrics across all models (`acc=NaN`, `precip_6h_mm=NA` for Pangu).
- `comparison_metrics_wide.csv` — Side-by-side table (`truth_mean`, `<model>_pred_mean`, `<model>_rmse`, `<model>_mae`, `<model>_bias`, `<model>_acc`).
- `comparison_summary.json` — Per-variable, per-model averages + `best_rmse_model`.
- `comparison_manifest.json` — Provenance pointing to exact source run directories.
- **Static visuals (all 7 canonical variables):**
  - `lead_rmse_mae_bias.png` — Multi-model RMSE/MAE/Bias curves vs. lead hours.
  - `scorecard.png` — Row-normalized RMSE heatmap with exact values (`NA` where not predicted).
  - `spatial_<var>_lead<H>h.png` — Multi-model spatial comparison panels.
  - `comparison_interactive.html` — Offline interactive HTML metric explorer.
- **Rolling animations (restricted to 1–2 variables via `--anim-vars`):**
  - Default: `--anim-vars temp_2m_C,geopotential_500hPa_m2s2`
  - Modes (`--anim-mode`): `rollout` (forecast lead steps `+6h..+Nd`), `init_series` (across init dates), or `both`.
  - Saved as `.mp4` (if `ffmpeg` is available) or `.gif` (via Pillow).
