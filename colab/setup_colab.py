"""One-command Google Colab environment installer and pre-flight checker.

Installs system binaries (`libeccodes0`, `libeccodes-tools`, `ffmpeg` on Linux/Colab)
and Python dependencies from `requirements-colab.txt` without clobbering Colab's
pre-installed CUDA-matched `jax` and `torch` runtimes.
"""

from __future__ import annotations

import argparse
import importlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import List, Optional

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from common.env_checks import (
    detect_nvidia_gpus,
    detect_system_ram_gb,
    is_colab,
    run_env_checks,
)

CORE_PREFIXES = (
    "cdsapi",
    "numpy",
    "xarray",
    "cfgrib",
    "eccodes",
    "netcdf4",
    "h5netcdf",
    "zarr",
    "pandas",
    "scipy",
    "matplotlib",
    "pillow",
    "pytest",
)
GRAPHCAST_PREFIXES = (
    "gcsfs",
    "dm-haiku",
    "dm-tree",
    "chex",
    "jraph",
    "dinosaur-dycore",
    "gdm-xarray-jax",
    "graphcast",
    "weathernext",
)


def _is_importable(module_name: str) -> bool:
    try:
        importlib.import_module(module_name)
        return True
    except Exception:
        return False


def filter_specs_for_profile(req_file: Path, profile: str = "all") -> List[str]:
    """Read `requirements-colab.txt` and filter specs for the chosen profile."""
    if profile == "datasets":
        return ["cdsapi>=0.7.0"]

    all_specs: List[str] = []
    for raw in req_file.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if line:
            all_specs.append(line)

    if profile == "all":
        return all_specs

    selected: List[str] = []
    for spec in all_specs:
        pkg_name = spec.split("@", 1)[0].split(">=", 1)[0].split("<=", 1)[0].split("==", 1)[0].split("[", 1)[0].strip().lower()
        if pkg_name in CORE_PREFIXES:
            selected.append(spec)
        elif profile == "graphcast" and pkg_name in GRAPHCAST_PREFIXES:
            selected.append(spec)
        elif profile == "fourcastnet" and pkg_name == "earth2studio":
            selected.append("earth2studio[fcn]>=0.4.0")
        elif profile == "pangu" and pkg_name == "earth2studio":
            selected.append("earth2studio[pangu]>=0.4.0")
    return selected


def install_system_apt_deps(dry_run: bool = False) -> None:
    """Install libeccodes and ffmpeg on Debian/Ubuntu (Colab) when running as root."""
    if not sys.platform.startswith("linux") or shutil.which("apt-get") is None:
        return

    need_eccodes = shutil.which("grib_ls") is None
    need_ffmpeg = shutil.which("ffmpeg") is None
    if not need_eccodes and not need_ffmpeg:
        print("[ok] System binaries (grib_ls / ffmpeg) already available.")
        return

    pkgs: List[str] = []
    if need_eccodes:
        pkgs.extend(["libeccodes0", "libeccodes-tools"])
    if need_ffmpeg:
        pkgs.append("ffmpeg")

    if hasattr(os, "geteuid") and os.geteuid() != 0:
        print(f"[INFO] Non-root Linux session; skipping apt-get for {pkgs}. Ensure libeccodes and ffmpeg are installed if needed.")
        return

    cmds = [
        ["apt-get", "update", "-qq"],
        ["apt-get", "install", "-y", "-qq", *pkgs],
    ]
    for cmd in cmds:
        if dry_run:
            print(f"[dry-run] {' '.join(cmd)}")
        else:
            print(f"[apt] {' '.join(cmd)}")
            subprocess.run(cmd, check=True)


def install_python_deps(profile: str = "all", dry_run: bool = False) -> None:
    """Install Colab Python packages while preserving Colab's pre-installed CUDA jax/torch."""
    req_file = ROOT_DIR / "requirements-colab.txt"
    specs = filter_specs_for_profile(req_file, profile=profile)

    if profile in ("graphcast", "all") and not _is_importable("jax"):
        specs.append("jax>=0.4.28")
    if profile in ("fourcastnet", "all") and not _is_importable("torch"):
        specs.append("torch>=2.2.0")
    if profile in ("pangu", "all") and not _is_importable("onnxruntime"):
        specs.append("onnxruntime-gpu>=1.17.0" if detect_nvidia_gpus() else "onnxruntime>=1.17.0")

    cmd = [sys.executable, "-m", "pip", "install", "-q", *specs]
    if dry_run:
        print(f"[dry-run] {' '.join(cmd)}")
        return
    print(f"[pip] Installing {len(specs)} package spec(s) for profile='{profile}'...")
    subprocess.run(cmd, check=True)


def configure_drive_links(drive_dir: Path, link_drive: bool = False, dry_run: bool = False) -> None:
    """Prepare persistent Google Drive directories and optionally symlink datasets/ and outputs/."""
    ds_target = drive_dir / "datasets"
    out_target = drive_dir / "outputs"
    if dry_run:
        print(f"[dry-run] Prepare persistent Drive folders: {ds_target}, {out_target}")
        if link_drive:
            print(f"[dry-run] Symlink {ROOT_DIR / 'datasets'} -> {ds_target} and {ROOT_DIR / 'outputs'} -> {out_target}")
        return

    ds_target.mkdir(parents=True, exist_ok=True)
    out_target.mkdir(parents=True, exist_ok=True)
    print(f"[drive] Persistent datasets dir: {ds_target}")
    print(f"[drive] Persistent outputs dir : {out_target}")

    if not link_drive:
        return

    for local_name, target in (("datasets", ds_target), ("outputs", out_target)):
        local_path = ROOT_DIR / local_name
        if local_path.is_symlink():
            if local_path.resolve() == target.resolve():
                print(f"[drive] {local_name}/ already linked -> {target}")
                continue
            local_path.unlink()
        elif local_path.exists():
            has_items = any(local_path.iterdir())
            if has_items:
                print(
                    f"[WARN] {local_path} already exists and is non-empty; not overwriting with symlink. "
                    f"Pass `--datasets-dir {ds_target}` / `--out-dir {out_target}` directly instead."
                )
                continue
            local_path.rmdir()
        local_path.symlink_to(target, target_is_directory=True)
        print(f"[drive] Linked {local_path} -> {target}")


def print_colab_disk_summary(drive_dir: Optional[Path] = None) -> None:
    """Show available disk space on Colab VM and optional Google Drive mount."""
    for label, path in (("Workspace disk", ROOT_DIR), ("Drive disk", drive_dir)):
        if path is None or not path.exists():
            continue
        usage = shutil.disk_usage(path)
        free_gb = usage.free / (1024 ** 3)
        total_gb = usage.total / (1024 ** 3)
        print(f"[disk] {label} ({path}): {free_gb:.1f} GB free / {total_gb:.1f} GB total")


def main() -> int:
    parser = argparse.ArgumentParser(description="Setup AIWP_test on Google Colab (apt + pip + pre-flight checks).")
    parser.add_argument(
        "--profile",
        choices=["all", "graphcast", "fourcastnet", "pangu", "datasets"],
        default="all",
        help="Dependency profile to install (default: all)",
    )
    parser.add_argument("--skip-apt", action="store_true", help="Skip apt-get install of libeccodes0/ffmpeg")
    parser.add_argument("--drive-dir", type=Path, default=None, help="Optional persistent Google Drive folder (e.g. /content/drive/MyDrive/AIWP_data)")
    parser.add_argument("--link-drive", action="store_true", help="Symlink repo datasets/ and outputs/ to --drive-dir when empty")
    parser.add_argument("--check-only", action="store_true", help="Run pre-flight checks without installing packages")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    print("=== AIWP_test Google Colab Setup ===")
    print(f"Workspace: {ROOT_DIR} | Colab detected: {is_colab()}")

    if not args.check_only:
        if not args.skip_apt:
            install_system_apt_deps(dry_run=args.dry_run)
        install_python_deps(profile=args.profile, dry_run=args.dry_run)

    if args.drive_dir is not None:
        configure_drive_links(args.drive_dir, link_drive=args.link_drive, dry_run=args.dry_run)

    if args.dry_run:
        print("[DRY-RUN] Colab setup plan complete.")
        return 0

    mode = "datasets" if args.profile == "datasets" else ("colab" if is_colab() else "linux_gpu_run")
    report = run_env_checks(mode=mode, require_venv=False)
    report.print_summary(f"Colab Pre-Flight ({mode})")

    gpus = detect_nvidia_gpus()
    ram_gb = detect_system_ram_gb()
    if gpus and max(v for _, v in gpus) < 20.0:
        print(
            "[TIP] Detected <=16 GB GPU VRAM (typical Colab T4). Use `--batch-size 1`, "
            "`XLA_PYTHON_CLIENT_PREALLOCATE=false` (automatic), and `--variant small` if 0.25-deg GraphCast OOMs."
        )
    if ram_gb is not None and ram_gb < 16.0:
        print(
            f"[TIP] System RAM is {ram_gb:.1f} GB: target specific months/date windows rather than "
            "multi-year ERA5 cubes on Colab Free."
        )
    print_colab_disk_summary(args.drive_dir)

    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
