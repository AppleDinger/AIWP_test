"""Unified Colab/headless global model selector & runner (one model per invocation).

Runs `graphcast` (or `gc_topmodel` alias), `fourcastnet`, or `pangu` over a
`ddmmyy-ddmmyy` global evaluation window, or imports/standardizes external
Pangu-Weather NetCDF outputs (`--import-path`).
Supports interactive prompts and strict `--non-interactive` CLI flags for Colab cells.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Dict, List, Optional, Tuple

import xarray as xr

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from common.download_common import prompt_choice, prompt_confirm, prompt_text
from common.env_checks import detect_nvidia_gpus, is_colab, run_env_checks
from common.era5_loader import build_init_schedule, parse_ddmmyy_range
from common.gui_prompts import FormField, GuiUnavailableError, can_use_gui, prompt_gui_form
from common.backends.fourcastnet_backend import check_required_files as fcn_check, run_fourcastnet
from common.backends.graphcast_backend import check_required_files as gc_check, run_graphcast
from common.metrics_io import infer_domain_info, save_run_outputs
from common.backends.pangu_backend import check_required_files as pangu_check, run_pangu
from common.backends.pangu_importer import import_pangu_outputs

MODEL_CHOICES = [
    ("graphcast", "Google DeepMind GraphCast / gc_topmodel (global 0.25 deg 13L/37L or 1.0 deg)"),
    ("fourcastnet", "NVIDIA FourCastNet / SFNO (global 0.25 deg, 13L, Earth2Studio)"),
    ("pangu", "Huawei Pangu-Weather (global 0.25 deg ONNX or import external NetCDF)"),
]

VARIANT_CHOICES = {
    "graphcast": [
        ("operational", "GraphCast_operational / gc_topmodel (0.25 deg, 13 pressure levels, precip output-only)"),
        ("graphcast", "GraphCast (0.25 deg, 37 pressure levels, precip input+output)"),
        ("small", "GraphCast_small (1.0 deg, 13 pressure levels, low VRAM / Colab T4 friendly)"),
    ],
    "fourcastnet": [
        ("fcnv2_sm", "FourCastNet v2 Small / SFNO (73 channels, 0.25 deg)"),
        ("fcn", "FourCastNet v1 / AFNO (26 channels, 0.25 deg)"),
    ],
    "pangu": [
        ("pangu24_6", "Pangu-Weather 24h+6h cascade (6-hourly steps)"),
        ("pangu24", "Pangu-Weather 24h model only (24-hourly steps)"),
        ("pangu6", "Pangu-Weather 6h model only (6-hourly steps)"),
    ],
}

DEFAULT_PRECISION = {
    "graphcast": "bf16",
    "fourcastnet": "fp16",
    "pangu": "fp32",
}


def _normalize_model_choice(raw_model: str) -> Tuple[str, Optional[str]]:
    if raw_model == "gc_topmodel":
        return "graphcast", "gc_topmodel"
    return raw_model, None


def _detect_gpus() -> List[str]:
    return [f"{name} ({vram_gb:.1f} GB)" for name, vram_gb in detect_nvidia_gpus()]


def _ask_int(prompt: str, default: int, min_val: int = 1, max_val: Optional[int] = None) -> int:
    def _val(raw: str) -> str:
        if not raw.lstrip("-").isdigit():
            raise ValueError("must be an integer")
        v = int(raw)
        if v < min_val or (max_val is not None and v > max_val):
            bound = f"{min_val}..{max_val}" if max_val is not None else f">= {min_val}"
            raise ValueError(f"must be in {bound}")
        return str(v)

    return int(prompt_text(prompt, default=str(default), validator=_val))


def _make_run_dir(out_root: Path, model: str, range_str: str, variant: str, x_days: int, stride_days: int, init_hour: str) -> Path:
    tag = f"{range_str.replace('-', '_')}_{variant}_h{init_hour}_d{x_days}_s{stride_days}"
    return out_root / model / tag


def _merge_shard_outputs(
    run_dir: Path,
    model: str,
    variant: str,
    range_str: str,
    stride_days: int,
    all_inits: List[dt.datetime],
    lead_hours: List[int],
    num_shards: int,
    hyperparams: Dict[str, Any],
    skip_plots: bool,
    save_zarr: bool,
) -> None:
    merged_rows: List[Dict[str, Any]] = []
    shard_ncs: List[xr.Dataset] = []
    domain_info: Dict[str, Any] = {}
    for sid in range(num_shards):
        sdir = run_dir / f"shard_{sid}of{num_shards}"
        csv_p = sdir / "metrics.csv"
        if csv_p.exists():
            with csv_p.open("r", encoding="utf-8") as f:
                merged_rows.extend(csv.DictReader(f))
        nc_p = sdir / "forecast.nc"
        if nc_p.exists():
            ds_s = xr.open_dataset(nc_p).load()
            shard_ncs.append(ds_s)
            if not domain_info:
                domain_info = infer_domain_info(ds_s)

    if not merged_rows:
        raise RuntimeError("No shard outputs found to merge.")

    for r in merged_rows:
        r["lead_hours"] = int(r["lead_hours"])
        for k in ("grid_deg", "lat_min", "lat_max", "lon_min", "lon_max"):
            r[k] = float(r[k])
        for k in ("n_lat", "n_lon"):
            r[k] = int(r[k])
        for k in ("pred_mean", "truth_mean", "rmse", "mae", "bias"):
            if r[k] not in ("NA", "NaN", ""):
                r[k] = float(r[k])
    merged_rows.sort(key=lambda r: (r["init_time"], r["lead_hours"], r["variable"]))

    forecast_ds = None
    if shard_ncs:
        forecast_ds = shard_ncs[0] if len(shard_ncs) == 1 else xr.concat(shard_ncs, dim="init_time").sortby("init_time")

    save_run_outputs(
        run_dir=run_dir,
        model=model,
        variant=variant,
        range_ddmmyy=range_str,
        stride_days=stride_days,
        init_times=all_inits,
        lead_hours_list=lead_hours,
        rows=merged_rows,
        forecast_ds=forecast_ds,
        domain_info=domain_info,
        hyperparams=hyperparams,
        precip_supported=(model == "graphcast"),
        skip_plots=skip_plots,
        save_zarr=save_zarr,
    )


def main() -> int:
    # Prevent XLA from preallocating all GPU memory up front (critical on Colab 16 GB T4)
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

    parser = argparse.ArgumentParser(
        description="Unified Colab global runner for GraphCast (gc_topmodel), FourCastNet, and Pangu-Weather (1 model per run)."
    )
    parser.add_argument("--model", choices=["graphcast", "gc_topmodel", "fourcastnet", "pangu"], default=None)
    parser.add_argument("--variant", type=str, default=None, help="Model checkpoint/variant")
    parser.add_argument("--range", dest="range_str", default=None, help="Date range ddmmyy-ddmmyy (e.g. 010124-310124)")
    parser.add_argument("--init-hour", choices=["00", "06", "12", "18", "all"], default=None, help="Init UTC cycle (default: 00)")
    parser.add_argument("--days", type=int, default=None, help="Forecast horizon in days (default: 10)")
    parser.add_argument("--stride-days", type=int, default=None, help="Stride between init dates in days (default: --days)")
    parser.add_argument("--batch-size", type=int, default=None, help="Batch size for GraphCast (default: 1)")
    parser.add_argument("--precision", choices=["bf16", "fp16", "fp32"], default=None)
    parser.add_argument("--device", type=str, default=None, help="auto, cpu, or cuda:0")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--auto-multi-gpu", action="store_true", help="Automatically shard across all detected GPUs")
    parser.add_argument("--datasets-dir", type=Path, default=None)
    parser.add_argument("--cache-root", type=Path, default=ROOT_DIR / "outputs")
    parser.add_argument("--out-dir", type=Path, default=ROOT_DIR / "outputs")
    parser.add_argument("--import-path", type=Path, default=None, help="Import external Pangu NetCDF file/folder")
    parser.add_argument("--zarr", action="store_true", help="Also write forecast.zarr alongside forecast.nc")
    parser.add_argument("--check-only", action="store_true", help="Verify weights + ERA5 GRIBs + env checks and exit")
    parser.add_argument("--skip-plots", action="store_true", help="Skip individual model plots")
    parser.add_argument("--gui", action="store_true", help="Open desktop Tkinter GUI selector (dropdowns)")
    parser.add_argument("--no-gui", action="store_true", help="Force terminal prompts instead of GUI")
    parser.add_argument("--non-interactive", action="store_true", help="Fail fast on missing inputs; never prompt")
    args = parser.parse_args()

    env_mode = "colab" if is_colab() else ("windows_local" if sys.platform.startswith("win") else "linux_gpu_run")
    env_report = run_env_checks(
        mode=env_mode,
        require_venv=False,
        strict_windows_hardware=False,
    )
    if not env_report.ok:
        env_report.print_summary("Pre-Run Environment Guard")
        return 1

    datasets_dir = args.datasets_dir
    if datasets_dir is None:
        if (ROOT_DIR / "datasets_2026").exists() and not (ROOT_DIR / "datasets").exists():
            datasets_dir = ROOT_DIR / "datasets_2026"
        else:
            datasets_dir = ROOT_DIR / "datasets"

    gpu_info = detect_nvidia_gpus()
    gpus = _detect_gpus()
    if not args.non_interactive and args.model is None:
        print("\n=== Unified Global AI Weather Model Runner (Colab) ===")
        print(f"Datasets dir: {datasets_dir}")
        if gpus:
            print(f"Detected {len(gpus)} GPU(s): " + " | ".join(gpus))
        else:
            print("Detected 0 NVIDIA GPUs (CPU fallback).")

    if not args.non_interactive and can_use_gui(force_gui=args.gui, no_gui=args.no_gui) and (args.gui or args.model is None):
        try:
            picked = prompt_gui_form(
                title="AIWP_test — Run Global AI Weather Model",
                instructions="Choose model, variant, DDMMYY-DDMMYY window (matching your downloaded ERA5 month), and output folders.",
                fields=[
                    FormField("model", "Model", "combo", default=args.model or "graphcast",
                              options=["graphcast", "fourcastnet", "pangu"], readonly_combo=True,
                              help_text="Pick one model per run so GPU VRAM clears cleanly between models (Default: graphcast)"),
                    FormField("variant", "Variant / Checkpoint", "combo", default=args.variant or "operational",
                              options=["operational", "small", "graphcast", "fcnv2_sm", "fcn", "pangu24_6", "pangu24", "pangu6"],
                              help_text="GraphCast: operational|small|graphcast | FourCastNet: fcnv2_sm|fcn | Pangu: pangu24_6|pangu24|pangu6"),
                    FormField("range_str", "Date Range (DDMMYY-DDMMYY)", "entry", default=args.range_str or "011217-211217",
                              help_text="Format: DDMMYY-DDMMYY (Example: 011217-211217 for Dec 1-21 2017, or 011217-031217 for POC)"),
                    FormField("init_hour", "Init Hour (UTC)", "combo", default=args.init_hour or "00",
                              options=["00", "06", "12", "18", "all"], readonly_combo=True,
                              help_text="UTC forecast start cycle (Default: 00)"),
                    FormField("days", "Forecast Days", "entry", default=str(args.days if args.days is not None else 10),
                              help_text="Forecast lead horizon 1..30 days (Example: 10, or 2 for POC; Default: 10)"),
                    FormField("stride_days", "Stride Days", "entry", default=str(args.stride_days if args.stride_days is not None else 10),
                              help_text="Spacing between init dates in days (Example: 10; Default: 10)"),
                    FormField("precision", "Precision", "combo", default=args.precision or "bf16",
                              options=["bf16", "fp16", "fp32"], readonly_combo=True,
                              help_text="GraphCast: bf16 | FourCastNet: fp16 | Pangu/CPU: fp32 (Default: bf16)"),
                    FormField("device", "Device", "combo", default=args.device or "auto",
                              options=["auto", "cuda:0", "cpu"], help_text="Example: 'auto', 'cuda:0', or 'cpu' (Default: auto)"),
                    FormField("datasets_dir", "Datasets Folder", "dir", default=str(datasets_dir),
                              help_text="Folder containing single_levels/ & pressure_levels/ GRIBs"),
                    FormField("out_dir", "Outputs & Cache Folder", "dir", default=str(args.out_dir),
                              help_text="Folder to save forecasts/metrics/plots and weights (Default: ./outputs)"),
                    FormField("check_only", "Pre-flight check only (verify GRIBs + weights without running GPU)", "bool",
                              default=args.check_only),
                ],
                submit_label="Launch Model",
            )
            if picked is None:
                print("Cancelled.")
                return 0
            args.model = picked["model"]
            args.variant = picked["variant"]
            args.range_str = picked["range_str"] or "011217-211217"
            args.init_hour = picked["init_hour"]
            args.days = int(picked["days"] or 10)
            args.stride_days = int(picked["stride_days"] or args.days)
            args.precision = picked["precision"]
            args.device = picked["device"] or "auto"
            if picked["datasets_dir"]:
                datasets_dir = Path(picked["datasets_dir"])
            if picked["out_dir"]:
                args.out_dir = Path(picked["out_dir"])
                args.cache_root = args.out_dir
            args.check_only = bool(picked["check_only"])
        except GuiUnavailableError:
            pass

    raw_model = args.model
    if raw_model is None:
        if args.non_interactive:
            raise ValueError("--model is required in --non-interactive mode.")
        raw_model = prompt_choice("Select ONE model to run:", MODEL_CHOICES, default_key="graphcast")
    model, alias_used = _normalize_model_choice(raw_model)

    variant = args.variant
    import_path = args.import_path
    if variant is None:
        default_var = VARIANT_CHOICES[model][0][0]
        if args.non_interactive:
            variant = default_var
        else:
            variant = prompt_choice(
                f"Select {model} checkpoint/variant:",
                VARIANT_CHOICES[model],
                default_key=default_var,
            )
    valid_variants = [v[0] for v in VARIANT_CHOICES[model]]
    if variant not in valid_variants:
        raise ValueError(f"Invalid --variant '{variant}' for {model}. Choose from: {valid_variants}")

    if model == "pangu" and import_path is None and not args.non_interactive:
        if prompt_confirm("Import pre-computed Pangu NetCDF outputs instead of running ONNX?", default=False):
            raw_p = prompt_text("Path to Pangu .nc file or directory")
            import_path = Path(raw_p)

    range_str = args.range_str
    if range_str is None:
        if args.non_interactive:
            raise ValueError("--range (ddmmyy-ddmmyy) is required in --non-interactive mode.")
        range_str = prompt_text(
            "Enter date range in DDMMYY-DDMMYY format (Example: 011217-211217 for Dec 1-21 2017)",
            default="011217-211217",
            validator=lambda s: (parse_ddmmyy_range(s), s)[1],
        )
    start_dt, end_dt = parse_ddmmyy_range(range_str)

    init_hour = args.init_hour
    if init_hour is None:
        if args.non_interactive:
            init_hour = "00"
        else:
            init_hour = prompt_choice(
                "Initialization UTC cycle:",
                [("00", "00:00 UTC"), ("06", "06:00 UTC"), ("12", "12:00 UTC"), ("18", "18:00 UTC"), ("all", "All 4 cycles (00/06/12/18)")],
                default_key="00",
            )

    x_days = args.days if args.days is not None else (
        10 if args.non_interactive else _ask_int("Forecast lead horizon in days", default=10, min_val=1, max_val=30)
    )
    stride_days = args.stride_days if args.stride_days is not None else (
        x_days if args.non_interactive else _ask_int("Stride between initialization dates (days)", default=x_days, min_val=1)
    )

    batch_size = args.batch_size if args.batch_size is not None else (
        1 if (args.non_interactive or model != "graphcast") else _ask_int("Batch size (parallel windows)", default=1, min_val=1)
    )
    precision = args.precision or (
        DEFAULT_PRECISION[model] if args.non_interactive else prompt_choice(
            "Numerical precision:",
            [("bf16", "bfloat16 (recommended for GraphCast)"), ("fp16", "float16 (recommended for FourCastNet)"), ("fp32", "float32 (default for Pangu ONNX / CPU)")],
            default_key=DEFAULT_PRECISION[model],
        )
    )
    device = args.device or ("auto" if args.non_interactive else prompt_text("Device ('auto', 'cpu', or 'cuda:0')", default="auto"))
    seed = args.seed if args.seed is not None else (0 if args.non_interactive else _ask_int("Random seed", default=0, min_val=0))

    if gpu_info and max(v for _, v in gpu_info) < 20.0 and model == "graphcast" and variant in ("operational", "graphcast") and device != "cpu":
        print(
            f"[TIP] Running global 0.25-deg GraphCast ({variant}) on {gpu_info[0][0]} ({gpu_info[0][1]:.1f} GB VRAM). "
            "Keep --batch-size 1; if VRAM OOM occurs on T4 16 GB, switch to `--variant small` (1.0 deg) or an L4/A100 runtime."
        )

    auto_multi_gpu = args.auto_multi_gpu
    if (
        model == "graphcast"
        and len(gpus) > 1
        and args.num_shards == 1
        and not args.non_interactive
        and not args.check_only
    ):
        auto_multi_gpu = prompt_confirm(f"Auto-shard across all {len(gpus)} detected GPUs?", default=True)

    init_times = build_init_schedule(start_dt, end_dt, x_days, stride_days, init_hour=init_hour)
    if not init_times:
        print(
            f"[FAIL] No initialization timestamps fit in {range_str} with --days {x_days} "
            f"(first init is start_date + {x_days} days = {(start_dt + dt.timedelta(days=x_days)).date()})."
        )
        return 1

    run_dir = _make_run_dir(args.out_dir, model, range_str, variant, x_days, stride_days, init_hour)
    lead_steps = x_days * 4
    expected_leads = (
        [24 * d for d in range(1, x_days + 1)]
        if (model == "pangu" and variant == "pangu24")
        else [(i + 1) * 6 for i in range(lead_steps)]
    )

    if not args.non_interactive:
        print("\n--- Run Summary ---")
        print(f"  Model / Variant : {model} ({alias_used or model}) / {variant}")
        print(f"  Range           : {range_str} (inits={len(init_times)}, first={init_times[0]}, last={init_times[-1]})")
        print(f"  Horizon / Step  : +{x_days}d ({len(expected_leads)} steps) | stride={stride_days}d | cycle={init_hour}")
        print(f"  Hyperparams     : batch={batch_size} | precision={precision} | device={device} | seed={seed}")
        print(f"  Output folder   : {run_dir}")
        if import_path is not None:
            print(f"  Import Pangu    : {import_path}")
        if not prompt_confirm("Launch this run?", default=True):
            print("Cancelled.")
            return 0

    if import_path is None:
        if model == "graphcast":
            missing = gc_check(variant, init_times, x_days, datasets_dir, args.cache_root)
        elif model == "fourcastnet":
            missing = fcn_check(variant, init_times, x_days, datasets_dir, args.cache_root)
        else:
            missing = pangu_check(variant, init_times, x_days, datasets_dir, args.cache_root)

        if missing:
            print(f"[FAIL] Missing required model/ERA5 files ({len(missing)}):")
            for m in missing[:25]:
                print(f"  - {m}")
            return 1
        print(f"[PASS] Pre-flight check passed for {model} ({variant}) | {len(init_times)} init(s).")
        if args.check_only:
            return 0

    if auto_multi_gpu and len(gpus) > 1 and not args.check_only:
        n_shards = len(gpus)
        procs: List[subprocess.Popen] = []
        for sid in range(n_shards):
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(sid)
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--model", model,
                "--variant", variant,
                "--range", range_str,
                "--init-hour", init_hour,
                "--days", str(x_days),
                "--stride-days", str(stride_days),
                "--batch-size", str(batch_size),
                "--precision", precision,
                "--device", device,
                "--seed", str(seed),
                "--num-shards", str(n_shards),
                "--shard-id", str(sid),
                "--datasets-dir", str(datasets_dir),
                "--cache-root", str(args.cache_root),
                "--out-dir", str(args.out_dir),
                "--skip-plots",
                "--non-interactive",
            ]
            if args.zarr:
                cmd.append("--zarr")
            print(f"[launch] GPU shard {sid}/{n_shards}")
            procs.append(subprocess.Popen(cmd, env=env))
        rc = max(p.wait() for p in procs)
        if rc != 0:
            print(f"[FAIL] One or more GPU workers failed (exit {rc}).")
            return rc
        _merge_shard_outputs(
            run_dir=run_dir,
            model=model,
            variant=variant,
            range_str=range_str,
            stride_days=stride_days,
            all_inits=init_times,
            lead_hours=expected_leads,
            num_shards=n_shards,
            hyperparams={"batch_size": batch_size, "precision": precision, "device": f"multi-gpu:{n_shards}", "seed": seed, "alias": alias_used},
            skip_plots=args.skip_plots,
            save_zarr=args.zarr,
        )
        return 0

    if args.shard_id < 0 or args.shard_id >= args.num_shards:
        raise ValueError(f"Invalid --shard-id {args.shard_id} for --num-shards {args.num_shards}")
    shard_inits = init_times[args.shard_id :: args.num_shards]
    if not shard_inits:
        print("[FAIL] No init timestamps assigned to this shard.")
        return 1

    target_dir = run_dir if args.num_shards == 1 else (run_dir / f"shard_{args.shard_id}of{args.num_shards}")
    hyperparams = {
        "batch_size": batch_size,
        "precision": precision,
        "device": device,
        "seed": seed,
        "init_hour": init_hour,
        "num_shards": args.num_shards,
        "shard_id": args.shard_id,
        "alias": alias_used,
    }

    if model == "pangu" and import_path is not None:
        used_inits, used_leads, rows, forecast_ds, domain_info, last_pred, last_truth, last_label = import_pangu_outputs(
            import_path=import_path,
            variant=variant,
            datasets_dir=datasets_dir,
            expected_inits=shard_inits,
            expected_leads=expected_leads,
        )
        precip_supported = False
    elif model == "graphcast":
        rows, forecast_ds, domain_info, last_pred, last_truth, last_label = run_graphcast(
            variant=variant,
            init_times=shard_inits,
            x_days=x_days,
            datasets_dir=datasets_dir,
            cache_root=args.cache_root,
            batch_size=batch_size,
            precision=precision,
            device=device,
            seed=seed,
        )
        used_inits, used_leads, precip_supported = shard_inits, expected_leads, True
    elif model == "fourcastnet":
        rows, forecast_ds, domain_info, last_pred, last_truth, last_label = run_fourcastnet(
            variant=variant,
            init_times=shard_inits,
            x_days=x_days,
            datasets_dir=datasets_dir,
            cache_root=args.cache_root,
            precision=precision,
            device=device,
            seed=seed,
        )
        used_inits, used_leads, precip_supported = shard_inits, expected_leads, False
    else:
        rows, forecast_ds, domain_info, last_pred, last_truth, last_label = run_pangu(
            variant=variant,
            init_times=shard_inits,
            x_days=x_days,
            datasets_dir=datasets_dir,
            cache_root=args.cache_root,
            device=device,
        )
        used_inits, used_leads, precip_supported = shard_inits, expected_leads, False

    save_run_outputs(
        run_dir=target_dir,
        model=model,
        variant=variant,
        range_ddmmyy=range_str,
        stride_days=stride_days,
        init_times=used_inits,
        lead_hours_list=used_leads,
        rows=rows,
        forecast_ds=forecast_ds,
        domain_info=domain_info,
        hyperparams=hyperparams,
        precip_supported=precip_supported,
        last_pred=last_pred,
        last_truth=last_truth,
        last_label=last_label,
        skip_plots=args.skip_plots,
        save_zarr=args.zarr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
