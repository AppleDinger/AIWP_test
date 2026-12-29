"""Build a complete air-gapped Linux HPC bundle from an internet-connected Windows (or Linux) PC.

Downloads into the repository root without polluting your local Windows `.venv`:
  1. `python_portable.tar.gz` (standalone Linux CPython 3.10-3.12, default 3.11)
  2. `wheelhouse/*.whl` (Linux manylinux wheels + VCS wheels for `graphcast` & `xarray_jax`)
  3. `outputs/gc_cache/` (GraphCast `.npz` checkpoints, normalization stats, sample template)
  4. `outputs/fcn_cache/` & `outputs/pangu_cache/` (FourCastNet SFNO + Pangu24/Pangu6 ONNX weights;
     optionally creates an isolated CPU-only `.hpc_prefetch_venv` if `earth2studio` is not in `.venv`)
  5. Optional global ERA5 datasets (`common/submit_cds_year.py`) or 2-day demo GRIBs
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Optional

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from common.download_common import (
    DATA_PROFILES,
    GCS_STATS_AND_SAMPLE,
    download_demo_2day,
    download_url,
    gcs_url,
    prompt_choice,
    prompt_confirm,
    prompt_text,
)
from common.env_checks import EnvCheckReport, check_python_version
from linux_hpc.download_setup_bundle import (
    PLATFORM_PRESETS,
    download_portable_python,
    download_wheelhouse,
    prefetch_earth2studio_models,
    probe_local_linux_cuda,
    select_graphcast_models,
    verify_graphcast_assets,
)


def _find_prefetch_python() -> Path:
    """Return a Python 3.10-3.12 executable on Windows/Linux for isolated Earth2Studio prefetch."""
    if (3, 10) <= (sys.version_info.major, sys.version_info.minor) <= (3, 12):
        return Path(sys.executable)
    if sys.platform.startswith("win") and shutil.which("py"):
        for ver in ("-3.11", "-3.12", "-3.10"):
            res = subprocess.run(["py", ver, "-c", "import sys; print(sys.executable)"], capture_output=True, text=True)
            if res.returncode == 0 and res.stdout.strip():
                return Path(res.stdout.strip())
    return Path(sys.executable)


def _ensure_isolated_e2s_venv(prefetch_dir: Path) -> Path:
    """Create an isolated CPU-only venv for downloading Earth2Studio weights without touching Windows .venv."""
    venv_py = prefetch_dir / ("Scripts/python.exe" if sys.platform.startswith("win") else "bin/python")
    if not venv_py.exists():
        base_py = _find_prefetch_python()
        print(f"[prefetch-venv] Creating isolated Earth2Studio cache venv with {base_py}...")
        subprocess.run([str(base_py), "-m", "venv", str(prefetch_dir)], check=True)
    check_res = subprocess.run([str(venv_py), "-c", "import earth2studio"], capture_output=True)
    if check_res.returncode != 0:
        print("[prefetch-venv] Installing CPU-only earth2studio[fcn,pangu] inside isolated .hpc_prefetch_venv...")
        subprocess.run([str(venv_py), "-m", "pip", "install", "--upgrade", "pip"], check=True)
        subprocess.run(
            [str(venv_py), "-m", "pip", "install", "earth2studio[fcn,pangu]>=0.4.0", "onnxruntime>=1.17.0"],
            check=True,
        )
    return venv_py


def _copy_pangu_onnx_to_top(pangu_dir: Path) -> None:
    """Ensure pangu_weather_24.onnx and pangu_weather_6.onnx are visible at outputs/pangu_cache/ top level."""
    if not pangu_dir.exists():
        return
    for fname in ("pangu_weather_24.onnx", "pangu_weather_6.onnx"):
        top = pangu_dir / fname
        if top.exists() and top.stat().st_size > 0:
            continue
        for match in sorted(pangu_dir.rglob(fname)):
            if match.stat().st_size > 0:
                shutil.copy2(match, top)
                print(f"[copied] {match} -> {top}")
                break


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build complete air-gapped Linux HPC bundle from Windows (or Linux) internet PC."
    )
    parser.add_argument(
        "--profile",
        choices=["graphcast", "fourcastnet", "pangu", "all"],
        default=None,
        help="Model family bundle to fetch (default: all)",
    )
    parser.add_argument(
        "--cuda",
        choices=["auto", "cuda12", "cuda13"],
        default="auto",
        help="Probed HPC CUDA family from `bash linux_hpc/hpc_probe.sh` (cuda12 or cuda13)",
    )
    parser.add_argument(
        "--python-version",
        choices=["3.10", "3.11", "3.12"],
        default="3.11",
        help="Target HPC Python version (3.10-3.12; default: 3.11)",
    )
    parser.add_argument(
        "--target-os",
        choices=[k for k in PLATFORM_PRESETS if k != "local"],
        default="linux_x86_64",
        help="Target Linux HPC architecture (default: linux_x86_64)",
    )
    parser.add_argument("--models", type=str, default=None, help="GraphCast checkpoint indices (0=all, or e.g. 1,3)")
    parser.add_argument("--cache-root", type=Path, default=ROOT_DIR / "outputs")
    parser.add_argument("--wheel-dir", type=Path, default=ROOT_DIR / "wheelhouse")
    parser.add_argument("--skip-wheels", action="store_true")
    parser.add_argument("--force-wheels", action="store_true")
    parser.add_argument("--no-portable-python", action="store_true")
    parser.add_argument(
        "--prefetch-e2s",
        action="store_true",
        help="Create isolated .hpc_prefetch_venv to download FourCastNet/Pangu weights if earth2studio is not in .venv",
    )
    parser.add_argument("--with-demo", action="store_true", help="Also fetch 2-day 1.0-deg ERA5 CDS demo")
    parser.add_argument("--with-datasets", action="store_true", help="Also run common/submit_cds_year.py to fetch ERA5 datasets")
    parser.add_argument("--cds-key", type=str, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--non-interactive", action="store_true")
    args = parser.parse_args()

    print("\n=== Air-Gapped HPC Offline Bundle Builder (`hpc_offline/`) ===")
    print("Note: Linux wheels are downloaded to `wheelhouse/` ONLY — never installed into your Windows `.venv`.")

    rep = EnvCheckReport()
    check_python_version(rep, mode="linux_gpu_build", target_python=args.python_version)
    if not rep.ok:
        rep.print_summary("Target HPC Python Check")
        return 1

    cuda_variant = args.cuda
    if not args.skip_wheels and cuda_variant == "auto":
        probed = probe_local_linux_cuda()
        if probed is not None:
            cuda_variant = probed
            print(f"[probe] Detected Linux CUDA family: {cuda_variant}")
        elif args.dry_run:
            cuda_variant = "cuda12"
            print("[NOTE] --dry-run previewing with cuda12 (run `bash linux_hpc/hpc_probe.sh` on your HPC to confirm cuda12 vs cuda13).")
        elif args.non_interactive:
            raise RuntimeError(
                "On Windows, specify `--cuda cuda12` or `--cuda cuda13` (after running `bash linux_hpc/hpc_probe.sh` on the HPC)."
            )
        else:
            print("\nBefore choosing CUDA, check your HPC node with: bash linux_hpc/hpc_probe.sh")
            cuda_variant = prompt_choice(
                "Which CUDA family did `hpc_probe.sh` report on your HPC?",
                [
                    ("cuda12", "CUDA 12.x (`jax[cuda12]` — most common on HPC clusters)"),
                    ("cuda13", "CUDA 13.x (`jax[cuda13]`)"),
                ],
                default_key="cuda12",
            )

    profile = args.profile
    if profile is None:
        if args.non_interactive:
            profile = "all"
        else:
            profile = prompt_choice(
                "Select model bundle profile to download:",
                [(k, v["description"]) for k, v in DATA_PROFILES.items()],
                default_key="all",
            )

    with_portable = not args.no_portable_python
    prefetch_e2s = args.prefetch_e2s
    if not args.non_interactive and not prefetch_e2s and profile in ("fourcastnet", "pangu", "all"):
        try:
            import earth2studio  # noqa: F401
        except ImportError:
            prefetch_e2s = prompt_confirm(
                "earth2studio is not in your Windows .venv. Create an isolated `.hpc_prefetch_venv` to download FourCastNet/Pangu weights too?",
                default=True,
            )

    ok = True
    portable_py_exe: Optional[Path] = None
    if with_portable:
        print("\n=== 1. Downloading Standalone Portable Linux Python ===")
        portable_py_exe = download_portable_python(
            ROOT_DIR / "python_portable.tar.gz",
            ROOT_DIR / "python_portable",
            target_os=args.target_os,
            python_version=args.python_version,
            dry_run=args.dry_run,
        )

    if not args.skip_wheels:
        print(f"\n=== 2. Building Linux Offline Wheelhouse ({args.target_os}, Python {args.python_version}, {cuda_variant}) ===")
        download_wheelhouse(
            args.wheel_dir,
            target_os=args.target_os,
            python_version=args.python_version,
            cuda_variant=cuda_variant,
            python_exe=portable_py_exe,
            force=args.force_wheels,
            dry_run=args.dry_run,
        )

    if profile in ("graphcast", "all"):
        print("\n=== 3. Downloading GraphCast Checkpoints & Stats (GCS) ===")
        gc_dir = args.cache_root / "gc_cache"
        selected_models = select_graphcast_models(args.models, non_interactive=args.non_interactive)
        for subpath in selected_models + GCS_STATS_AND_SAMPLE:
            download_url(gcs_url(subpath), gc_dir / Path(subpath).name, dry_run=args.dry_run)

        demo_files = None
        if args.with_demo:
            demo_files = download_demo_2day(
                gc_dir / "era5_2day",
                dry_run=args.dry_run,
                cds_key=args.cds_key,
                non_interactive=args.non_interactive,
            )
        if not args.dry_run:
            ok = verify_graphcast_assets(gc_dir, selected_models, demo_files) and ok

    if profile in ("fourcastnet", "pangu", "all"):
        print("\n=== 4. Downloading FourCastNet & Pangu-Weather Weights ===")
        e2s_py: Optional[Path] = portable_py_exe
        if prefetch_e2s and not args.dry_run:
            e2s_py = _ensure_isolated_e2s_venv(ROOT_DIR / ".hpc_prefetch_venv")
        ok = prefetch_earth2studio_models(
            profile,
            args.cache_root,
            python_exe=e2s_py,
            dry_run=args.dry_run,
        ) and ok
        if not args.dry_run:
            _copy_pangu_onnx_to_top(args.cache_root / "pangu_cache")

    if args.with_datasets and not args.dry_run:
        print("\n=== 5. Checking/Downloading Global ERA5 Datasets ===")
        from common.submit_cds_year import main as cds_main
        prev_argv = sys.argv
        try:
            sys.argv = ["submit_cds_year.py"] + (["--non-interactive"] if args.non_interactive else [])
            if args.cds_key:
                sys.argv.extend(["--cds-key", args.cds_key])
            ok = (cds_main() == 0) and ok
        finally:
            sys.argv = prev_argv

    if args.dry_run:
        print("\n[DRY-RUN] Offline HPC bundle plan complete.")
        return 0

    from hpc_offline.verify_offline_bundle import verify_bundle
    bundle_ok = verify_bundle(ROOT_DIR, cache_root=args.cache_root, wheel_dir=args.wheel_dir)
    if ok and bundle_ok:
        print("\n[PASS] Air-gapped HPC bundle ready! Transfer repo + wheelhouse/ + python_portable.tar.gz + outputs/ + datasets/ to HPC, then run:")
        print("       bash hpc_offline/install_on_hpc.sh")
        return 0
    print("\n[WARN] Bundle built with warnings/incomplete items (review summary above).")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
