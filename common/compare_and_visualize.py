"""Strictly gated multi-model comparison, CSV merger, static scorecards, and rolling animations.

Refuses to run unless ALL required models (`graphcast` / `gc_topmodel`, `fourcastnet`, `pangu`)
are present AND cover the exact same `(init_time, lead_hours)` evaluation pairs
and compatible spatial domain. On any mismatch, reports exact gaps and suggests
the maximum overlapping window (or reports no overlap if none exists).
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
from pathlib import Path
import shutil
import sys
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import matplotlib
matplotlib.use("Agg")
from matplotlib import animation
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from common.download_common import prompt_choice, prompt_confirm, prompt_text
from common.era5_loader import build_init_schedule, parse_ddmmyy_range
from common.gui_prompts import FormField, GuiUnavailableError, can_use_gui, prompt_gui_form
from common.metrics_io import ACC_NOTE, CANONICAL_VARS, CSV_FIELDNAMES, write_csv_with_fallback

MODEL_DIR_ALIASES = {
    "gc_topmodel": "graphcast",
}


def _canonical_model_name(name: str) -> str:
    return MODEL_DIR_ALIASES.get(name.strip().lower(), name.strip().lower())


def discover_manifests(out_root: Path, models: Sequence[str]) -> Dict[str, List[Tuple[Path, Dict[str, Any]]]]:
    """Find all manifest.json files per model under outputs/<model>/*/manifest.json."""
    found: Dict[str, List[Tuple[Path, Dict[str, Any]]]] = {m: [] for m in models}
    for m in models:
        mdir = out_root / _canonical_model_name(m)
        if not mdir.exists():
            continue
        for mp in sorted(mdir.glob("*/manifest.json")):
            try:
                data = json.loads(mp.read_text(encoding="utf-8"))
                found[m].append((mp.parent, data))
            except Exception:
                continue
    return found


def _manifest_pairs(manifest: Dict[str, Any]) -> Set[Tuple[str, int]]:
    inits = manifest.get("init_times", [])
    leads = manifest.get("lead_hours", [])
    return {(str(t), int(h)) for t in inits for h in leads}


def _find_best_matching_run(
    runs: List[Tuple[Path, Dict[str, Any]]],
    target_pairs: Set[Tuple[str, int]],
) -> Optional[Tuple[Path, Dict[str, Any]]]:
    if not runs:
        return None
    for rdir, man in runs:
        if target_pairs.issubset(_manifest_pairs(man)):
            return rdir, man
    return max(runs, key=lambda item: len(_manifest_pairs(item[1]) & target_pairs))


def compute_max_overlap(
    discovered: Dict[str, List[Tuple[Path, Dict[str, Any]]]],
    models: Sequence[str],
) -> Optional[Dict[str, Any]]:
    """Compute the largest overlapping (init_time, lead_hours) set across one run per model."""
    for m in models:
        if not discovered.get(m):
            return None

    best: Optional[Dict[str, Any]] = None
    from itertools import product

    for combo in product(*(discovered[m] for m in models)):
        pair_sets = [_manifest_pairs(man) for _, man in combo]
        common_pairs = set.intersection(*pair_sets)
        if not common_pairs:
            continue
        common_inits = sorted({t for t, _ in common_pairs})
        common_leads = sorted({
            h for _, h in common_pairs
            if all((t, h) in common_pairs for t in common_inits)
        })
        if not common_leads:
            continue
        score = len(common_inits) * len(common_leads)
        if best is None or score > best["score"]:
            init_dts = [dt.datetime.fromisoformat(t) for t in common_inits]
            max_days = max(common_leads) // 24
            start_guess = min(init_dts) - dt.timedelta(days=max(1, max_days))
            end_guess = max(init_dts)
            best = {
                "score": score,
                "init_times": common_inits,
                "lead_hours": common_leads,
                "range_ddmmyy": f"{start_guess.strftime('%d%m%y')}-{end_guess.strftime('%d%m%y')}",
                "days": max(1, max_days),
                "run_dirs": {m: str(rdir) for m, (rdir, _) in zip(models, combo)},
            }
    return best


def verify_gate(
    out_root: Path,
    models: Sequence[str],
    target_inits: Sequence[dt.datetime],
    target_leads: Sequence[int],
    regrid_to: Optional[float] = None,
) -> Tuple[bool, Dict[str, Tuple[Path, Dict[str, Any]]], Optional[Dict[str, Any]]]:
    """Enforce strict multi-model matching gate. Returns (ok, selected_runs, max_overlap)."""
    target_init_strs = [t.strftime("%Y-%m-%dT%H:%M:%S") for t in target_inits]
    target_pairs = {(t, int(h)) for t in target_init_strs for h in target_leads}

    discovered = discover_manifests(out_root, models)
    selected: Dict[str, Tuple[Path, Dict[str, Any]]] = {}
    errors: List[str] = []

    for m in models:
        runs = discovered.get(m, [])
        if not runs:
            errors.append(f"  - {m}: NO runs found under {out_root / _canonical_model_name(m)}")
            continue
        match = _find_best_matching_run(runs, target_pairs)
        assert match is not None
        rdir, man = match
        avail_pairs = _manifest_pairs(man)
        missing_pairs = sorted(target_pairs - avail_pairs)
        extra_pairs = sorted(avail_pairs - target_pairs)
        if missing_pairs or extra_pairs:
            m_inits = sorted({t for t, _ in missing_pairs})
            e_inits = sorted({t for t, _ in extra_pairs})
            m_leads = sorted({h for _, h in missing_pairs})
            errors.append(
                f"  - {m} ({rdir.name}): mismatch | missing_inits={m_inits[:4]}{'...' if len(m_inits) > 4 else ''} "
                f"| extra_inits={e_inits[:4]}{'...' if len(e_inits) > 4 else ''} | missing_leads={m_leads}"
            )
        selected[m] = (rdir, man)

    if not errors and len(selected) == len(models) and regrid_to is None:
        grids = {m: selected[m][1].get("domain", {}).get("grid_deg") for m in models}
        shapes = {
            m: (
                selected[m][1].get("domain", {}).get("n_lat"),
                selected[m][1].get("domain", {}).get("n_lon"),
            )
            for m in models
        }
        if len(set(grids.values())) > 1 or len(set(shapes.values())) > 1:
            errors.append(
                f"  - Spatial grid mismatch across models: grids={grids}, shapes={shapes}. "
                "Re-run with matching global grid resolution or pass --regrid-to <deg> (e.g. --regrid-to 0.25 or 1.0)."
            )

    if errors:
        print("\n[GATE FAILED] Cannot run multi-model comparison:")
        for err in errors:
            print(err)
        overlap = compute_max_overlap(discovered, models)
        if overlap is None:
            print("\n[overlap] No overlapping (init_time, lead_hours) window found across required models.")
        else:
            print(
                f"\n[overlap] Maximum overlap found across {list(models)}: "
                f"{len(overlap['init_times'])} init(s) x {len(overlap['lead_hours'])} lead(s) "
                f"(first={overlap['init_times'][0]}, last={overlap['init_times'][-1]}, max_lead=+{max(overlap['lead_hours'])}h)"
            )
            print("  Suggested overlap command:")
            print(
                f"  python common/compare_and_visualize.py --models {','.join(models)} "
                f"--range {overlap['range_ddmmyy']} --days {overlap['days']} --non-interactive"
            )
        return False, selected, overlap

    return True, selected, None


def _load_metrics_rows(run_dir: Path, manifest: Dict[str, Any], target_pairs: Set[Tuple[str, int]]) -> List[Dict[str, Any]]:
    csv_name = manifest.get("artifacts", {}).get("metrics_csv") or "metrics.csv"
    csv_path = run_dir / csv_name
    rows: List[Dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            init_iso = r["init_time"].replace(" ", "T") + ":00"
            if (init_iso, int(r["lead_hours"])) in target_pairs:
                rows.append(r)
    return rows


def _build_wide_rows(
    all_rows: List[Dict[str, Any]],
    models: Sequence[str],
) -> Tuple[List[str], List[Dict[str, Any]]]:
    grouped: Dict[Tuple[str, str, int, str], Dict[str, Dict[str, Any]]] = {}
    for r in all_rows:
        key = (r["init_time"], r["valid_time"], int(r["lead_hours"]), r["variable"])
        grouped.setdefault(key, {})[_canonical_model_name(r["model"])] = r

    wide_fields = ["init_time", "valid_time", "lead_hours", "variable", "truth_mean"]
    for m in models:
        wide_fields.extend([f"{m}_pred_mean", f"{m}_rmse", f"{m}_mae", f"{m}_bias", f"{m}_acc"])

    wide_rows: List[Dict[str, Any]] = []
    for (init_t, valid_t, lead_h, var) in sorted(
        grouped.keys(),
        key=lambda k: (k[0], k[2], CANONICAL_VARS.index(k[3]) if k[3] in CANONICAL_VARS else 99),
    ):
        by_m = grouped[(init_t, valid_t, lead_h, var)]
        truth_vals = [
            by_m[_canonical_model_name(m)]["truth_mean"]
            for m in models
            if _canonical_model_name(m) in by_m and by_m[_canonical_model_name(m)]["truth_mean"] not in ("NA", "NaN", "")
        ]
        row: Dict[str, Any] = {
            "init_time": init_t,
            "valid_time": valid_t,
            "lead_hours": lead_h,
            "variable": var,
            "truth_mean": truth_vals[0] if truth_vals else "NA",
        }
        for m in models:
            mr = by_m.get(_canonical_model_name(m))
            if mr is None:
                row[f"{m}_pred_mean"] = "NA"
                row[f"{m}_rmse"] = "NA"
                row[f"{m}_mae"] = "NA"
                row[f"{m}_bias"] = "NA"
                row[f"{m}_acc"] = "NaN"
            else:
                row[f"{m}_pred_mean"] = mr["pred_mean"]
                row[f"{m}_rmse"] = mr["rmse"]
                row[f"{m}_mae"] = mr["mae"]
                row[f"{m}_bias"] = mr["bias"]
                row[f"{m}_acc"] = mr.get("acc", "NaN")
        wide_rows.append(row)
    return wide_fields, wide_rows


def _write_comparison_plots(
    all_rows: List[Dict[str, Any]],
    forecasts: Dict[str, xr.Dataset],
    models: Sequence[str],
    out_dir: Path,
    tag: str,
    anim_vars: Sequence[str],
    anim_mode: str,
) -> List[str]:
    saved: List[str] = []
    leads = sorted({int(r["lead_hours"]) for r in all_rows})
    colors = {"graphcast": "#2563eb", "gc_topmodel": "#2563eb", "fourcastnet": "#16a34a", "pangu": "#ea580c"}

    fig, axes = plt.subplots(len(CANONICAL_VARS), 3, figsize=(15, 2.5 * len(CANONICAL_VARS)), sharex=True)
    for r_idx, var in enumerate(CANONICAL_VARS):
        for c_idx, metric in enumerate(("rmse", "mae", "bias")):
            ax = axes[r_idx, c_idx]
            for m in models:
                cm = _canonical_model_name(m)
                ys = []
                valid_leads = []
                for lh in leads:
                    vals = [
                        float(r[metric])
                        for r in all_rows
                        if _canonical_model_name(r["model"]) == cm and r["variable"] == var and int(r["lead_hours"]) == lh
                        and r[metric] not in ("NA", "NaN", "")
                    ]
                    if vals:
                        valid_leads.append(lh)
                        ys.append(float(np.mean(vals)))
                if valid_leads:
                    ax.plot(valid_leads, ys, marker="o", linewidth=1.6, label=m, color=colors.get(m))
            if r_idx == 0:
                ax.set_title(metric.upper())
            if c_idx == 0:
                ax.set_ylabel(var)
            ax.grid(alpha=0.3)
            if r_idx == 0 and c_idx == 2:
                ax.legend(loc="upper left", fontsize=8)
    for c_idx in range(3):
        axes[-1, c_idx].set_xlabel("Lead Time (hours)")
    fig.suptitle(f"3-Model Global Comparison vs Lead Time ({tag})")
    fig.tight_layout()
    lead_png = out_dir / "lead_rmse_mae_bias.png"
    fig.savefig(lead_png, dpi=150)
    plt.close(fig)
    saved.append(str(lead_png))

    mat = np.full((len(CANONICAL_VARS), len(models)), np.nan)
    for i, var in enumerate(CANONICAL_VARS):
        for j, m in enumerate(models):
            cm = _canonical_model_name(m)
            vals = [
                float(r["rmse"])
                for r in all_rows
                if _canonical_model_name(r["model"]) == cm and r["variable"] == var and r["rmse"] not in ("NA", "NaN", "")
            ]
            if vals:
                mat[i, j] = float(np.mean(vals))

    norm_mat = np.zeros_like(mat)
    for i in range(len(CANONICAL_VARS)):
        row_vals = mat[i]
        finite = row_vals[np.isfinite(row_vals)]
        if finite.size and np.max(finite) > 0:
            norm_mat[i] = row_vals / np.max(finite)
        else:
            norm_mat[i] = np.nan

    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    im = ax.imshow(norm_mat, cmap="RdYlGn_r", aspect="auto", vmin=0.4, vmax=1.05)
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels(models)
    ax.set_yticks(range(len(CANONICAL_VARS)))
    ax.set_yticklabels(CANONICAL_VARS)
    for i in range(len(CANONICAL_VARS)):
        for j in range(len(models)):
            txt = f"{mat[i, j]:.3f}" if np.isfinite(mat[i, j]) else "NA"
            ax.text(j, i, txt, ha="center", va="center", color="#0f172a", fontweight="bold")
    ax.set_title(f"Mean RMSE Scorecard ({tag}) [NA = Not Predicted]")
    fig.colorbar(im, ax=ax, label="Row-Normalized RMSE (lower/green = better)")
    fig.tight_layout()
    sc_png = out_dir / "scorecard.png"
    fig.savefig(sc_png, dpi=150)
    plt.close(fig)
    saved.append(str(sc_png))

    if forecasts:
        ref_m = models[0]
        ref_ds = forecasts[ref_m]
        last_lead = int(ref_ds["lead_hours"].values[-1])
        last_init = ref_ds["init_time"].values[-1]
        for var in anim_vars:
            if var not in ref_ds:
                continue
            fig, axes = plt.subplots(1, len(models), figsize=(5.2 * len(models), 4.0))
            if len(models) == 1:
                axes = [axes]
            vals = [forecasts[m][var].sel(init_time=last_init, lead_hours=last_lead) for m in models if var in forecasts[m]]
            vmin = float(min(np.nanmin(v.values) for v in vals)) if vals else 0.0
            vmax = float(max(np.nanmax(v.values) for v in vals)) if vals else 1.0
            for ax, m in zip(axes, models):
                if var in forecasts[m] and not np.all(np.isnan(forecasts[m][var].sel(init_time=last_init, lead_hours=last_lead).values)):
                    forecasts[m][var].sel(init_time=last_init, lead_hours=last_lead).plot(
                        ax=ax, cmap="RdYlBu_r", vmin=vmin, vmax=vmax
                    )
                    ax.set_title(f"{m}: {var} (+{last_lead}h)")
                else:
                    ax.text(0.5, 0.5, f"{m}\n{var}: NA", ha="center", va="center", transform=ax.transAxes)
                    ax.set_title(f"{m}: {var} (NA)")
            fig.tight_layout()
            sp_png = out_dir / f"spatial_{var}_lead{last_lead}h.png"
            fig.savefig(sp_png, dpi=150)
            plt.close(fig)
            saved.append(str(sp_png))

        has_ffmpeg = shutil.which("ffmpeg") is not None
        if not has_ffmpeg:
            print("[INFO] ffmpeg not found in PATH; saving rolling animations as .gif via Pillow.")
        for var in anim_vars:
            if var not in ref_ds:
                continue
            mode_list = ["rollout", "init_series"] if anim_mode == "both" else [anim_mode]
            for mode in mode_list:
                if mode == "rollout":
                    frames_coords = [(ref_ds["init_time"].values[-1], int(lh)) for lh in ref_ds["lead_hours"].values]
                    frame_titles = [f"+{lh}h" for _, lh in frames_coords]
                else:
                    fixed_lh = int(ref_ds["lead_hours"].values[-1])
                    frames_coords = [(t0, fixed_lh) for t0 in ref_ds["init_time"].values]
                    frame_titles = [str(np.datetime64(t0, "h")) + f" (+{fixed_lh}h)" for t0, _ in frames_coords]

                if len(frames_coords) < 2:
                    continue

                fig, axes = plt.subplots(1, len(models), figsize=(4.8 * len(models), 3.6))
                if len(models) == 1:
                    axes = [axes]

                sample_vals = [
                    forecasts[m][var].sel(init_time=frames_coords[0][0], lead_hours=frames_coords[0][1]).values
                    for m in models
                    if var in forecasts[m]
                ]
                finite_vals = [v[np.isfinite(v)] for v in sample_vals if np.any(np.isfinite(v))]
                vmin = float(min(np.min(v) for v in finite_vals)) if finite_vals else 0.0
                vmax = float(max(np.max(v) for v in finite_vals)) if finite_vals else 1.0

                imgs = []
                for ax, m in zip(axes, models):
                    arr0 = forecasts[m][var].sel(init_time=frames_coords[0][0], lead_hours=frames_coords[0][1]).values
                    im = ax.imshow(arr0, origin="lower", cmap="RdYlBu_r", vmin=vmin, vmax=vmax, aspect="auto")
                    ax.set_title(f"{m} ({frame_titles[0]})")
                    imgs.append(im)
                fig.colorbar(imgs[0], ax=axes, shrink=0.85, label=var)
                suptitle = fig.suptitle(f"{var} | {mode} ({tag})")

                def _update(f_idx: int):
                    t0, lh = frames_coords[f_idx]
                    for ax, im, m in zip(axes, imgs, models):
                        arr = forecasts[m][var].sel(init_time=t0, lead_hours=lh).values
                        im.set_data(arr)
                        ax.set_title(f"{m} ({frame_titles[f_idx]})")
                    suptitle.set_text(f"{var} | {mode}: {frame_titles[f_idx]}")
                    return imgs

                anim = animation.FuncAnimation(fig, _update, frames=len(frames_coords), interval=450, blit=False)
                ext = "mp4" if has_ffmpeg else "gif"
                anim_path = out_dir / f"anim_{var}_{mode}.{ext}"
                writer = animation.FFMpegWriter(fps=2) if has_ffmpeg else animation.PillowWriter(fps=2)
                anim.save(str(anim_path), writer=writer)
                plt.close(fig)
                saved.append(str(anim_path))

    html_path = out_dir / "comparison_interactive.html"
    payload = [
        {
            "model": r["model"],
            "lead_hours": int(r["lead_hours"]),
            "variable": r["variable"],
            "rmse": None if r["rmse"] in ("NA", "NaN", "") else float(r["rmse"]),
            "mae": None if r["mae"] in ("NA", "NaN", "") else float(r["mae"]),
            "bias": None if r["bias"] in ("NA", "NaN", "") else float(r["bias"]),
        }
        for r in all_rows
    ]
    html_path.write_text(
        f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>3-Model Global Comparison ({tag})</title>
<style>body{{font-family:system-ui,sans-serif;margin:20px;background:#f8fafc}}canvas{{background:#fff;border-radius:8px;box-shadow:0 1px 3px rgba(0,0,0,.1);max-width:1100px;width:100%}}</style>
</head><body>
<h2>3-Model Global Comparison ({tag})</h2>
<label>Variable: <select id="v"></select></label>
<label style="margin-left:16px">Metric: <select id="m"><option value="rmse">RMSE</option><option value="mae">MAE</option><option value="bias">Bias</option></select></label>
<br><br><canvas id="c" width="1050" height="400"></canvas>
<script>
const DATA={json.dumps(payload)};
const vars=[...new Set(DATA.map(d=>d.variable))];
const vEl=document.getElementById('v'),mEl=document.getElementById('m');
vars.forEach(x=>{{const o=document.createElement('option');o.value=x;o.textContent=x;vEl.appendChild(o);}});
const colors={{graphcast:'#2563eb',gc_topmodel:'#2563eb',fourcastnet:'#16a34a',pangu:'#ea580c'}};
function draw(){{
  const c=document.getElementById('c'),ctx=c.getContext('2d'),W=c.width,H=c.height,pad=50;
  ctx.clearRect(0,0,W,H);
  const varName=vEl.value, met=mEl.value;
  const sub=DATA.filter(d=>d.variable===varName && d[met]!==null);
  const models=[...new Set(sub.map(d=>d.model))];
  const leads=[...new Set(sub.map(d=>d.lead_hours))].sort((a,b)=>a-b);
  if(!leads.length){{ctx.fillText('No numeric data (NA)',pad,80);return;}}
  const series=models.map(m=>({{m,pts:leads.map(l=>{{const r=sub.filter(d=>d.model===m&&d.lead_hours===l);return r.length?r.reduce((a,b)=>a+b[met],0)/r.length:null;}})}}));
  const flat=series.flatMap(s=>s.pts).filter(x=>x!==null);
  const minY=Math.min(...flat),maxY=Math.max(...flat);
  series.forEach((s,si)=>{{
    ctx.strokeStyle=colors[s.m]||'#334155';ctx.lineWidth=2.5;ctx.beginPath();
    s.pts.forEach((y,i)=>{{if(y===null)return;const px=pad+(i/Math.max(1,leads.length-1))*(W-2*pad);const py=H-pad-((y-minY)/Math.max(1e-9,maxY-minY))*(H-2*pad);if(i===0)ctx.moveTo(px,py);else ctx.lineTo(px,py);}});
    ctx.stroke();ctx.fillStyle=ctx.strokeStyle;ctx.fillText(s.m,pad+si*110,24);
  }});
  ctx.fillStyle='#0f172a';ctx.fillText(maxY.toFixed(2),4,pad);ctx.fillText(minY.toFixed(2),4,H-pad);
  ctx.fillText('Lead (h): '+leads[0]+' -> '+leads[leads.length-1],pad,H-14);
}}
vEl.addEventListener('change',draw);mEl.addEventListener('change',draw);draw();
</script></body></html>""",
        encoding="utf-8",
    )
    saved.append(str(html_path))
    return saved


def run_comparison(
    out_root: Path,
    models: Sequence[str],
    range_str: str,
    x_days: int,
    stride_days: int,
    init_hour: str = "00",
    anim_vars: Sequence[str] = ("temp_2m_C", "geopotential_500hPa_m2s2"),
    anim_mode: str = "rollout",
    regrid_to: Optional[float] = None,
) -> int:
    start_dt, end_dt = parse_ddmmyy_range(range_str)
    target_inits = build_init_schedule(start_dt, end_dt, x_days, stride_days, init_hour=init_hour)
    if not target_inits:
        print(f"[FAIL] No init timestamps generated for {range_str} with --days {x_days}.")
        return 1
    target_leads = [(i + 1) * 6 for i in range(x_days * 4)]

    ok, selected, _ = verify_gate(out_root, models, target_inits, target_leads, regrid_to=regrid_to)
    if not ok:
        return 1

    target_pairs = {(t.strftime("%Y-%m-%dT%H:%M:%S"), int(h)) for t in target_inits for h in target_leads}
    all_rows: List[Dict[str, Any]] = []
    forecasts: Dict[str, xr.Dataset] = {}

    for m in models:
        rdir, man = selected[m]
        all_rows.extend(_load_metrics_rows(rdir, man, target_pairs))
        nc_name = man.get("artifacts", {}).get("forecast_nc")
        if nc_name and (rdir / nc_name).exists():
            ds = xr.open_dataset(rdir / nc_name).load()
            ds = ds.sel(init_time=[np.datetime64(t, "ns") for t in target_inits], lead_hours=target_leads)
            if regrid_to is not None:
                new_lat = np.arange(-90.0, 90.0 + 1e-9, regrid_to)
                new_lon = np.arange(0.0, 360.0 - 1e-9, regrid_to)
                ds = ds.interp(lat=new_lat, lon=new_lon, method="linear")
            forecasts[m] = ds

    tag = f"{range_str.replace('-', '_')}_h{init_hour}_d{x_days}_s{stride_days}"
    comp_dir = out_root / "comparison" / tag
    comp_dir.mkdir(parents=True, exist_ok=True)

    long_csv = write_csv_with_fallback(comp_dir / "comparison_metrics.csv", CSV_FIELDNAMES, all_rows)
    wide_fields, wide_rows = _build_wide_rows(all_rows, models)
    wide_csv = write_csv_with_fallback(comp_dir / "comparison_metrics_wide.csv", wide_fields, wide_rows)

    summary: Dict[str, Any] = {"acc_note": ACC_NOTE, "models": list(models), "variables": {}}
    print(f"\n=== 3-Model Global Comparison Summary ({tag}) ===")
    for var in CANONICAL_VARS:
        v_entry: Dict[str, Any] = {}
        best_m = None
        best_rmse = float("inf")
        for m in models:
            cm = _canonical_model_name(m)
            rmses = [float(r["rmse"]) for r in all_rows if _canonical_model_name(r["model"]) == cm and r["variable"] == var and r["rmse"] not in ("NA", "NaN", "")]
            maes = [float(r["mae"]) for r in all_rows if _canonical_model_name(r["model"]) == cm and r["variable"] == var and r["mae"] not in ("NA", "NaN", "")]
            biases = [float(r["bias"]) for r in all_rows if _canonical_model_name(r["model"]) == cm and r["variable"] == var and r["bias"] not in ("NA", "NaN", "")]
            if rmses:
                mr = round(float(np.mean(rmses)), 4)
                v_entry[m] = {"mean_rmse": mr, "mean_mae": round(float(np.mean(maes)), 4), "mean_bias": round(float(np.mean(biases)), 4), "mean_acc": "NaN"}
                if mr < best_rmse:
                    best_rmse = mr
                    best_m = m
            else:
                v_entry[m] = {"mean_rmse": "NA", "mean_mae": "NA", "mean_bias": "NA", "mean_acc": "NaN"}
        v_entry["best_rmse_model"] = best_m or "NA"
        summary["variables"][var] = v_entry
        cols = " | ".join(f"{m}={v_entry[m]['mean_rmse']}" for m in models)
        print(f"  {var:<26} | {cols} | best={v_entry['best_rmse_model']}")

    (comp_dir / "comparison_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    saved_plots = _write_comparison_plots(all_rows, forecasts, models, comp_dir, tag, anim_vars, anim_mode)

    comp_manifest = {
        "schema_version": "1.0",
        "models": list(models),
        "source_runs": {m: str(selected[m][0]) for m in models},
        "range_ddmmyy": range_str,
        "init_times": [t.strftime("%Y-%m-%dT%H:%M:%S") for t in target_inits],
        "lead_hours": target_leads,
        "anim_vars": list(anim_vars),
        "anim_mode": anim_mode,
        "acc_note": ACC_NOTE,
        "artifacts": [str(long_csv), str(wide_csv), *saved_plots],
    }
    (comp_dir / "comparison_manifest.json").write_text(json.dumps(comp_manifest, indent=2) + "\n", encoding="utf-8")

    print(f"\n[PASS] Gated comparison outputs written to {comp_dir}:")
    for p in [long_csv, wide_csv, *saved_plots]:
        print(f"  - {p}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Gated multi-model global comparison & rolling animation generator.")
    parser.add_argument("--models", type=str, default="graphcast,fourcastnet,pangu", help="Comma-separated required models")
    parser.add_argument("--range", dest="range_str", default=None, help="ddmmyy-ddmmyy date range")
    parser.add_argument("--init-hour", choices=["00", "06", "12", "18", "all"], default=None)
    parser.add_argument("--days", type=int, default=None)
    parser.add_argument("--stride-days", type=int, default=None)
    parser.add_argument(
        "--anim-vars",
        type=str,
        default=None,
        help="1-2 variables to animate (default: temp_2m_C,geopotential_500hPa_m2s2)",
    )
    parser.add_argument("--anim-mode", choices=["rollout", "init_series", "both"], default=None)
    parser.add_argument("--regrid-to", type=float, default=None, help="Optional common global grid resolution in deg")
    parser.add_argument("--out-dir", type=Path, default=ROOT_DIR / "outputs")
    parser.add_argument("--gui", action="store_true", help="Open desktop Tkinter GUI selector (dropdowns)")
    parser.add_argument("--no-gui", action="store_true", help="Force terminal prompts instead of GUI")
    parser.add_argument("--non-interactive", action="store_true")
    args = parser.parse_args()

    if not args.non_interactive and can_use_gui(force_gui=args.gui, no_gui=args.no_gui) and (args.gui or args.range_str is None):
        try:
            picked = prompt_gui_form(
                title="AIWP_test — Compare Models & Generate Visuals",
                instructions="Match the exact DDMMYY-DDMMYY window, Init Hour, Days, and Stride used in run_model.py.",
                fields=[
                    FormField("models", "Models (comma-separated)", "entry", default=args.models,
                              help_text="Example: graphcast,fourcastnet,pangu (Default: graphcast,fourcastnet,pangu)"),
                    FormField("range_str", "Date Range (DDMMYY-DDMMYY)", "entry", default=args.range_str or "011217-211217",
                              help_text="Example: 011217-211217 or 011217-031217 (Default: 011217-211217)"),
                    FormField("init_hour", "Init Hour (UTC)", "combo", default=args.init_hour or "00",
                              options=["00", "06", "12", "18", "all"], readonly_combo=True),
                    FormField("days", "Lead Days", "entry", default=str(args.days if args.days is not None else 10),
                              help_text="Example: 10 (or 2 for POC; Default: 10)"),
                    FormField("stride_days", "Stride Days", "entry", default=str(args.stride_days if args.stride_days is not None else 10),
                              help_text="Example: 10 (or 2 for POC; Default: 10)"),
                    FormField("anim_vars", "Animation Variables (1-2 comma-separated)", "entry",
                              default=args.anim_vars or "temp_2m_C,geopotential_500hPa_m2s2"),
                    FormField("anim_mode", "Animation Mode", "combo", default=args.anim_mode or "rollout",
                              options=["rollout", "init_series", "both"], readonly_combo=True),
                    FormField("regrid_to", "Common Grid (deg)", "combo",
                              default=(str(args.regrid_to) if args.regrid_to is not None else "none"),
                              options=["none", "1.0", "0.25"], readonly_combo=True,
                              help_text="Pick '1.0' when comparing GraphCast small (1.0d) against 0.25d models; otherwise 'none'"),
                    FormField("out_dir", "Outputs Folder", "dir", default=str(args.out_dir)),
                ],
                submit_label="Run Comparison",
            )
            if picked is None:
                print("Cancelled.")
                return 0
            args.models = picked["models"] or "graphcast,fourcastnet,pangu"
            args.range_str = picked["range_str"] or "011217-211217"
            args.init_hour = picked["init_hour"] or "00"
            args.days = int(picked["days"] or 10)
            args.stride_days = int(picked["stride_days"] or args.days)
            args.anim_vars = picked["anim_vars"] or "temp_2m_C,geopotential_500hPa_m2s2"
            args.anim_mode = picked["anim_mode"] or "rollout"
            args.regrid_to = None if picked["regrid_to"] == "none" else float(picked["regrid_to"])
            if picked["out_dir"]:
                args.out_dir = Path(picked["out_dir"])
        except GuiUnavailableError:
            pass

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    if not models:
        raise ValueError("--models cannot be empty.")

    if args.range_str is not None:
        range_str = args.range_str
    elif args.non_interactive:
        raise ValueError("--range (ddmmyy-ddmmyy) is required in --non-interactive mode.")
    else:
        range_str = prompt_text(
            "Enter comparison date range in DDMMYY-DDMMYY format (Example: 011217-211217 for Dec 1-21 2017)",
            default="011217-211217",
            validator=lambda s: (parse_ddmmyy_range(s), s)[1],
        )

    init_hour = args.init_hour or ("00" if args.non_interactive else prompt_text("Init hour (00/06/12/18/all)", default="00"))
    x_days = args.days if args.days is not None else (10 if args.non_interactive else int(prompt_text("Lead horizon (days)", default="10")))
    stride_days = args.stride_days if args.stride_days is not None else (x_days if args.non_interactive else int(prompt_text("Stride (days)", default=str(x_days))))

    raw_anim = args.anim_vars or (
        "temp_2m_C,geopotential_500hPa_m2s2"
        if args.non_interactive
        else prompt_text("Variables to animate (1-2 comma-separated)", default="temp_2m_C,geopotential_500hPa_m2s2")
    )
    anim_vars = [v.strip() for v in raw_anim.split(",") if v.strip()]
    if not (1 <= len(anim_vars) <= 2):
        raise ValueError(f"--anim-vars must specify 1 or 2 variables (got {anim_vars}).")

    anim_mode = args.anim_mode or (
        "rollout"
        if args.non_interactive
        else prompt_choice(
            "Animation mode:",
            [("rollout", "Animate forecast lead steps (+6h..+Nd)"), ("init_series", "Animate across init dates"), ("both", "Generate both animations")],
            default_key="rollout",
        )
    )

    if not args.non_interactive:
        print(f"\n[config] models={models} | range={range_str} | days={x_days} | stride={stride_days} | anim_vars={anim_vars}")
        if not prompt_confirm("Run gated comparison?", default=True):
            return 0

    return run_comparison(
        out_root=args.out_dir,
        models=models,
        range_str=range_str,
        x_days=x_days,
        stride_days=stride_days,
        init_hour=init_hour,
        anim_vars=anim_vars,
        anim_mode=anim_mode,
        regrid_to=args.regrid_to,
    )


if __name__ == "__main__":
    raise SystemExit(main())
