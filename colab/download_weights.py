"""Download model weights, GraphCast normalization stats, and optional 2-day ERA5 demo for Colab."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import sys
from typing import List, Optional

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from common.download_common import (
    DATA_PROFILES,
    FALLBACK_MODELS,
    GCS_STATS_AND_SAMPLE,
    download_demo_2day,
    download_url,
    gcs_url,
    is_nonempty,
    list_available_models,
    prompt_choice,
    prompt_confirm,
    prompt_text,
)
from common.gui_prompts import FormField, GuiUnavailableError, can_use_gui, prompt_gui_form

VARIANT_TO_SUBPATH = {
    "small": FALLBACK_MODELS[0],
    "graphcast": FALLBACK_MODELS[1],
    "operational": FALLBACK_MODELS[2],
    "gc_topmodel": FALLBACK_MODELS[2],
}


def select_graphcast_models(
    models_arg: Optional[str],
    variant: Optional[str],
    non_interactive: bool,
) -> List[str]:
    """Select GraphCast checkpoint subpaths via `--variant`, `--models`, or interactive menu."""
    if variant is not None:
        if variant == "all":
            return list(FALLBACK_MODELS)
        if variant not in VARIANT_TO_SUBPATH:
            raise ValueError(f"Unknown GraphCast variant '{variant}'. Choose from: all, operational, graphcast, small.")
        return [VARIANT_TO_SUBPATH[variant]]

    available = list_available_models()
    print("\nAvailable GraphCast checkpoints (gs://dm_graphcast/params/):")
    print("  0) ALL available models")
    for idx, (subpath, size_bytes) in enumerate(available, start=1):
        name = Path(subpath).name
        size_str = f" ({size_bytes / (1024 ** 2):.1f} MB)" if size_bytes else ""
        print(f"  {idx}) {name}{size_str}")

    if models_arg is None:
        raw = "0" if non_interactive else prompt_text("Select GraphCast checkpoint(s) (0 for all, or comma indices)", default="0")
    else:
        raw = models_arg.strip()

    tokens = [t.strip() for t in raw.split(",") if t.strip()]
    if "0" in tokens:
        return [subpath for subpath, _ in available]

    chosen: List[str] = []
    for tok in tokens:
        if not tok.isdigit() or not (1 <= int(tok) <= len(available)):
            raise ValueError(f"Invalid GraphCast selection: {tok!r} (valid: 0..{len(available)})")
        subpath = available[int(tok) - 1][0]
        if subpath not in chosen:
            chosen.append(subpath)
    return chosen


def _copy_pangu_onnx_to_top(pangu_dir: Path) -> None:
    """Expose pangu_weather_24.onnx and pangu_weather_6.onnx at outputs/pangu_cache/ top level."""
    if not pangu_dir.exists():
        return
    for fname in ("pangu_weather_24.onnx", "pangu_weather_6.onnx"):
        top = pangu_dir / fname
        if is_nonempty(top):
            continue
        for match in sorted(pangu_dir.rglob(fname)):
            if is_nonempty(match):
                shutil.copy2(match, top)
                print(f"[cached] {top}")
                break


def prefetch_earth2studio_models(
    profile: str,
    cache_root: Path,
    dry_run: bool = False,
) -> bool:
    """Download FourCastNet SFNO and/or Pangu-Weather ONNX weights via Earth2Studio."""
    targets = []
    if profile in ("fourcastnet", "all"):
        targets.append(("SFNO", "FourCastNet v2 Small (SFNO 73ch)", cache_root / "fcn_cache"))
    if profile in ("pangu", "all"):
        targets.append(("Pangu24", "Pangu-Weather 24h ONNX", cache_root / "pangu_cache"))
        targets.append(("Pangu6", "Pangu-Weather 6h ONNX", cache_root / "pangu_cache"))

    if not targets:
        return True

    if dry_run:
        for cls_name, label, dest in targets:
            print(f"[dry-run] earth2studio.models.px.{cls_name}.load_default_package() -> {dest} ({label})")
        return True

    prev_cache = os.environ.get("EARTH2STUDIO_CACHE")
    os.environ["EARTH2STUDIO_CACHE"] = str((targets[0][2]).resolve())
    try:
        from earth2studio.models import px as e2_px
    except ImportError as exc:
        print(
            f"[WARN] earth2studio is not installed ({exc}). "
            "Run `python colab/setup_colab.py --profile all` first to download FourCastNet/Pangu weights."
        )
        return False
    finally:
        if prev_cache is None:
            os.environ.pop("EARTH2STUDIO_CACHE", None)
        else:
            os.environ["EARTH2STUDIO_CACHE"] = prev_cache

    try:
        for cls_name, label, dest in targets:
            dest.mkdir(parents=True, exist_ok=True)
            os.environ["EARTH2STUDIO_CACHE"] = str(dest.resolve())
            print(f"[fetch] {label} -> {dest}")
            cls = getattr(e2_px, cls_name)
            cls.load_default_package()
            print(f"[saved] {label} cached in {dest}")
    finally:
        if prev_cache is None:
            os.environ.pop("EARTH2STUDIO_CACHE", None)
        else:
            os.environ["EARTH2STUDIO_CACHE"] = prev_cache

    if profile in ("pangu", "all"):
        _copy_pangu_onnx_to_top(cache_root / "pangu_cache")
    return True


def verify_graphcast_assets(
    gc_dir: Path,
    selected_models: List[str],
    demo_files: Optional[tuple] = None,
) -> bool:
    missing: List[str] = []
    for subpath in selected_models + GCS_STATS_AND_SAMPLE:
        p = gc_dir / Path(subpath).name
        if not is_nonempty(p):
            missing.append(str(p))
    if demo_files is not None:
        for p in demo_files:
            if not is_nonempty(p):
                missing.append(str(p))
    if missing:
        print(f"\n[FAIL] Missing GraphCast setup files ({len(missing)}):")
        for m in missing:
            print(f"  - {m}")
        return False
    return True


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download GraphCast, FourCastNet, Pangu-Weather weights/stats and optional 2-day demo for Google Colab."
    )
    parser.add_argument(
        "--profile",
        choices=["graphcast", "fourcastnet", "pangu", "all"],
        default=None,
        help="Model family weights to download (default: all)",
    )
    parser.add_argument(
        "--variant",
        choices=["all", "operational", "gc_topmodel", "graphcast", "small"],
        default=None,
        help="Shortcut to download a specific GraphCast checkpoint (saves disk/time on Colab)",
    )
    parser.add_argument("--models", type=str, default=None, help="GraphCast indices (0=all, or e.g. 1,3)")
    parser.add_argument("--cache-root", type=Path, default=ROOT_DIR / "outputs", help="Root outputs/ cache folder")
    parser.add_argument("--with-demo", action="store_true", help="Also fetch 2-day 1.0-deg ERA5 CDS demo")
    parser.add_argument("--cds-key", type=str, default=None, help="36-char CDS API key (only needed with --with-demo)")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--gui", action="store_true", help="Open desktop Tkinter GUI selector (dropdowns)")
    parser.add_argument("--no-gui", action="store_true", help="Force terminal prompts instead of GUI")
    parser.add_argument("--non-interactive", action="store_true")
    args = parser.parse_args()

    if not args.non_interactive and can_use_gui(force_gui=args.gui, no_gui=args.no_gui) and (args.gui or args.profile is None):
        try:
            picked = prompt_gui_form(
                title="AIWP_test — Download Model Checkpoints & Normalization Stats",
                instructions="Choose which model weights and GraphCast resolution variant to cache.",
                fields=[
                    FormField("profile", "Weight Bundle", "combo", default=args.profile or "all",
                              options=["all", "graphcast", "fourcastnet", "pangu"], readonly_combo=True,
                              help_text="'all' downloads GraphCast + FourCastNet + Pangu checkpoints (Default: all)"),
                    FormField("variant", "GraphCast Variant", "combo", default=args.variant or "operational",
                              options=["operational", "small", "graphcast", "all"], readonly_combo=True,
                              help_text="'operational' (0.25d 13L Pro), 'small' (1.0d 13L Free T4), 'graphcast' (0.25d 37L A100)"),
                    FormField("cache_root", "Cache Root Folder", "dir", default=str(args.cache_root),
                              help_text="Folder to save checkpoints/stats (Default: ./outputs)"),
                    FormField("with_demo", "Also download tiny 2-day 1.0-deg CDS demo GRIBs", "bool", default=args.with_demo),
                ],
                submit_label="Download Weights",
            )
            if picked is None:
                print("Cancelled.")
                return 0
            args.profile = picked["profile"] or "all"
            args.variant = picked["variant"] or "operational"
            if picked["cache_root"]:
                args.cache_root = Path(picked["cache_root"])
            args.with_demo = bool(picked["with_demo"])
        except GuiUnavailableError:
            pass

    profile = args.profile
    if profile is None:
        if args.non_interactive:
            profile = "all"
        else:
            profile = prompt_choice(
                "Select model weight bundle to download:",
                [(k, v["description"]) for k, v in DATA_PROFILES.items()],
                default_key="all",
            )

    with_demo = args.with_demo
    if not args.non_interactive and not with_demo:
        with_demo = prompt_confirm("Also download the 2-day 1.0-deg CDS demo GRIBs?", default=False)

    ok = True
    if profile in ("graphcast", "all"):
        print("\n=== 1. GraphCast Checkpoints & Stats (GCS) ===")
        gc_dir = args.cache_root / "gc_cache"
        selected_models = select_graphcast_models(args.models, args.variant, non_interactive=args.non_interactive)
        for subpath in selected_models + GCS_STATS_AND_SAMPLE:
            download_url(gcs_url(subpath), gc_dir / Path(subpath).name, dry_run=args.dry_run)

        demo_files = None
        if with_demo:
            print("\n=== 1b. 2-Day ERA5 Demo (CDS) ===")
            demo_files = download_demo_2day(
                gc_dir / "era5_2day",
                dry_run=args.dry_run,
                cds_key=args.cds_key,
                non_interactive=args.non_interactive,
            )

        if not args.dry_run:
            ok = verify_graphcast_assets(gc_dir, selected_models, demo_files) and ok

    if profile in ("fourcastnet", "pangu", "all"):
        print("\n=== 2. FourCastNet / Pangu-Weather Weights ===")
        ok = prefetch_earth2studio_models(profile, args.cache_root, dry_run=args.dry_run) and ok

    if args.dry_run:
        print("\n[DRY-RUN] Colab weights plan complete.")
        return 0
    if ok:
        print(f"\n[PASS] Model weights cached under {args.cache_root}. Ready for `python colab/run_model.py`.")
        return 0
    print("\n[WARN] Weight download finished with warnings/missing items (see above).")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
