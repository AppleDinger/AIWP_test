"""Headless offline bundle, model weight, stats, and wheelhouse downloader.

Run this on an internet-connected machine (Windows PC or HPC login node) to
prepare everything for air-gapped compute nodes that cannot run `pip` online:
  - `python_portable.tar.gz` + `python_portable/` (self-contained Linux Python 3.11
    with `_ctypes`, `libffi`, `ssl`, `pip`, `venv` — bypasses old HPC Python 3.8 / pip 19)
  - `wheelhouse/*.whl` (including `pip`, `setuptools`, `wheel`, and all dependencies)
  - Model weights/stats in `outputs/gc_cache/`, `outputs/fcn_cache/`, `outputs/pangu_cache/`
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))

from download_common import (
    DATA_PROFILES,
    GCS_STATS_AND_SAMPLE,
    ROOT_DIR,
    download_demo_2day,
    download_url,
    gcs_url,
    is_nonempty,
    list_available_models,
    prompt_choice,
    prompt_confirm,
    prompt_text,
)

PLATFORM_PRESETS = {
    "linux_x86_64": ["manylinux2014_x86_64", "manylinux_2_17_x86_64", "manylinux_2_28_x86_64"],
    "linux_aarch64": ["manylinux2014_aarch64", "manylinux_2_17_aarch64", "manylinux_2_28_aarch64"],
    "local": [],
}

PBS_LATEST_RELEASE_API = "https://api.github.com/repos/astral-sh/python-build-standalone/releases/latest"
PBS_LATEST_WEB = "https://github.com/astral-sh/python-build-standalone/releases/latest"


def split_requirements_file(req_file: Path, target_os: str = "linux_x86_64") -> Tuple[List[str], List[str]]:
    """Split a requirements file into (pypi_specs, vcs_specs) for `target_os`."""
    pypi_specs: List[str] = []
    vcs_specs: List[str] = []
    target_is_linux = target_os.startswith("linux") or (target_os == "local" and sys.platform.startswith("linux"))
    for raw in req_file.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if ";" in line:
            pkg_part, marker = [p.strip() for p in line.split(";", 1)]
            if 'sys_platform == "linux"' in marker and not target_is_linux:
                continue
            if 'sys_platform != "linux"' in marker and target_is_linux:
                continue
            line = pkg_part
        if "@ git+" in line or line.startswith("git+"):
            url = line.split("@", 1)[1].strip() if "@ git+" in line else line
            vcs_specs.append(url)
        else:
            pypi_specs.append(line)
    return pypi_specs, vcs_specs


def _is_native_match(target_os: str, python_version: str, python_exe: Path) -> bool:
    if target_os == "local":
        return True
    if not sys.platform.startswith("linux"):
        return False
    # Check python_exe's actual version and architecture
    if python_exe.resolve() == Path(sys.executable).resolve():
        cur_py = f"{sys.version_info.major}.{sys.version_info.minor}"
        arch = platform.machine().lower()
    else:
        res = subprocess.run(
            [str(python_exe), "-c", "import sys, platform; print(f'{sys.version_info.major}.{sys.version_info.minor}|{platform.machine().lower()}')"],
            capture_output=True,
            text=True,
            check=True,
        )
        cur_py, arch = res.stdout.strip().split("|", 1)
    if cur_py != python_version:
        return False
    if "x86_64" in target_os:
        return arch in ("x86_64", "amd64")
    if "aarch64" in target_os:
        return arch in ("aarch64", "arm64")
    return False


def _pip_major_version(python_exe: Path) -> int:
    try:
        res = subprocess.run([str(python_exe), "-m", "pip", "--version"], capture_output=True, text=True, check=True)
        ver = res.stdout.strip().split()[1]
        return int(ver.split(".")[0])
    except Exception:
        return 0


def _resolve_pbs_asset_url(python_version: str, arch: str) -> str:
    prefix = f"cpython-{python_version}."
    suffix = f"{arch}-unknown-linux-gnu-install_only.tar.gz"

    # 1. Try GitHub REST API
    try:
        req = urllib.request.Request(PBS_LATEST_RELEASE_API, headers={"User-Agent": "AIWP_test-setup"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            rel = json.loads(resp.read().decode("utf-8"))
        matches = [
            a["browser_download_url"]
            for a in rel.get("assets", [])
            if a.get("name", "").startswith(prefix) and a.get("name", "").endswith(suffix)
        ]
        if matches:
            return matches[0]
    except Exception:
        pass

    # 2. Fallback: follow /releases/latest redirect and query /releases/expanded_assets/<tag> (no API rate limit)
    req2 = urllib.request.Request(PBS_LATEST_WEB, headers={"User-Agent": "AIWP_test-setup"})
    with urllib.request.urlopen(req2, timeout=20) as resp2:
        final_url = resp2.geturl()
    tag = final_url.rstrip("/").split("/")[-1]
    assets_url = f"https://github.com/astral-sh/python-build-standalone/releases/expanded_assets/{tag}"
    req3 = urllib.request.Request(assets_url, headers={"User-Agent": "AIWP_test-setup"})
    with urllib.request.urlopen(req3, timeout=20) as resp3:
        html = resp3.read().decode("utf-8", errors="ignore")
    pattern = re.compile(rf'href="([^"]*{re.escape(prefix)}[^"]*{re.escape(suffix)})"')
    m = pattern.search(html)
    if not m:
        raise RuntimeError(f"Could not locate portable Python asset matching {prefix}*{suffix} in release {tag}.")
    href = m.group(1)
    return href if href.startswith("http") else f"https://github.com{href}"


def download_portable_python(
    dest_tar: Path,
    extract_dir: Path,
    target_os: str = "linux_x86_64",
    python_version: str = "3.11",
    dry_run: bool = False,
) -> Optional[Path]:
    """Download (and on Linux, extract) standalone Linux CPython with _ctypes/libffi/ssl/pip."""
    if target_os == "local":
        print("[skip] Portable Linux Python skipped for --target-os local.")
        return None
    arch = "aarch64" if target_os == "linux_aarch64" else "x86_64"

    if dry_run:
        print(f"[dry-run] Fetch python-build-standalone cpython-{python_version} ({arch}-unknown-linux-gnu) -> {dest_tar}")
        return None

    if not is_nonempty(dest_tar):
        url = _resolve_pbs_asset_url(python_version, arch)
        download_url(url, dest_tar, dry_run=False)
    else:
        print(f"[skip] {dest_tar}")

    if sys.platform.startswith("linux"):
        py_bin = extract_dir / "bin" / "python3"
        if not py_bin.exists():
            print(f"[extract] Extracting {dest_tar.name} -> {extract_dir}")
            extract_dir.mkdir(parents=True, exist_ok=True)
            with tarfile.open(dest_tar, "r:gz") as tf:
                for member in tf.getmembers():
                    parts = Path(member.name).parts
                    if len(parts) <= 1:
                        continue
                    member.name = str(Path(*parts[1:]))
                    tf.extract(member, path=extract_dir)
        return py_bin
    return None


def download_wheelhouse(
    wheel_dir: Path,
    target_os: str = "linux_x86_64",
    python_version: str = "3.11",
    python_exe: Optional[Path] = None,
    force: bool = False,
    dry_run: bool = False,
) -> None:
    wheel_dir.mkdir(parents=True, exist_ok=True)
    py_exe = python_exe or Path(sys.executable)
    py_tuple = tuple(int(p) for p in python_version.split(".")[:2])
    req_file = ROOT_DIR / ("requirements-py311.txt" if py_tuple >= (3, 10) else "requirements.txt")

    sig = f"{target_os}|{python_version}|{req_file.name}"
    marker = wheel_dir / ".wheels_complete"
    if marker.exists() and marker.read_text(encoding="utf-8").strip() == sig and not force:
        print(f"[skip] Wheelhouse already built for {sig} ({wheel_dir})")
        return

    pypi_specs, vcs_specs = split_requirements_file(req_file, target_os=target_os)
    use_native = dry_run and False
    if not dry_run:
        use_native = _is_native_match(target_os, python_version, py_exe)
    elif sys.platform.startswith("linux") and target_os != "local" and python_version == f"{sys.version_info.major}.{sys.version_info.minor}":
        use_native = True

    # 1. Always download pip/setuptools/wheel first (supports bootstrapping on ancient pip 19.x too)
    boot_cmd = [str(py_exe), "-m", "pip", "download", "--dest", str(wheel_dir)]
    if not use_native:
        for p in PLATFORM_PRESETS.get(target_os, []):
            boot_cmd.extend(["--platform", p])
        boot_cmd.extend(["--python-version", python_version, "--only-binary=:all:"])
    boot_cmd.extend(["pip", "setuptools", "wheel"])

    if dry_run:
        print(f"[dry-run] {' '.join(boot_cmd)}")
    else:
        print(f"[wheel 1/3] {' '.join(boot_cmd)}")
        subprocess.run(boot_cmd, check=True)

    # If native pip is old (< 21, e.g., pip 19.2.3 on HPC), run subsequent commands via the newly downloaded pip wheel
    env = os.environ.copy()
    if not dry_run and use_native and _pip_major_version(py_exe) < 21:
        pip_whls = sorted(wheel_dir.glob("pip-*.whl"))
        if pip_whls:
            prev_pp = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = f"{pip_whls[-1]}{os.pathsep}{prev_pp}" if prev_pp else str(pip_whls[-1])
            print(f"[info] Using downloaded pip wheel via PYTHONPATH: {pip_whls[-1].name}")

    # 2. Download/build all PyPI dependencies (excluding git+ URLs)
    if use_native:
        pypi_cmd = [
            str(py_exe), "-m", "pip", "wheel",
            "--wheel-dir", str(wheel_dir),
            "--find-links", str(wheel_dir),
            *pypi_specs,
        ]
    else:
        plat_flags: List[str] = []
        for p in PLATFORM_PRESETS.get(target_os, []):
            plat_flags.extend(["--platform", p])
        pypi_cmd = [
            str(py_exe), "-m", "pip", "download",
            "--dest", str(wheel_dir),
            *plat_flags,
            "--python-version", python_version,
            "--only-binary=:all:",
            *pypi_specs,
        ]

    if dry_run:
        print(f"[dry-run] {' '.join(pypi_cmd)}")
    else:
        print(f"[wheel 2/3] Building/downloading {len(pypi_specs)} PyPI specs from {req_file.name}...")
        subprocess.run(pypi_cmd, check=True, env=env)

    # 3. Build pure-Python VCS wheels (--no-deps so --only-binary never clashes with git+ URLs)
    if vcs_specs:
        vcs_cmd = [
            str(py_exe), "-m", "pip", "wheel",
            "--no-deps",
            "--wheel-dir", str(wheel_dir),
            *vcs_specs,
        ]
        if dry_run:
            print(f"[dry-run] {' '.join(vcs_cmd)}")
        else:
            print(f"[wheel 3/3] Building VCS wheels: {', '.join(vcs_specs)}")
            subprocess.run(vcs_cmd, check=True, env=env)

    if not dry_run:
        marker.write_text(f"{sig}\n", encoding="utf-8")


def select_graphcast_models(models_arg: Optional[str], non_interactive: bool) -> List[str]:
    available = list_available_models()
    print("\nAvailable GraphCast checkpoints (gs://dm_graphcast/params/):")
    print("  0) ALL available models")
    for idx, (subpath, size_bytes) in enumerate(available, start=1):
        name = Path(subpath).name
        size_str = f" ({size_bytes / (1024 ** 2):.1f} MB)" if size_bytes else ""
        print(f"  {idx}) {name}{size_str}")

    if models_arg is None:
        if non_interactive:
            raw = "0"
        else:
            raw = prompt_text("Select GraphCast checkpoint(s) (0 for all, or comma indices)", default="0")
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


def prefetch_earth2studio_models(
    profile: str,
    cache_root: Path,
    python_exe: Optional[Path] = None,
    dry_run: bool = False,
) -> bool:
    """Pre-download Earth2Studio packages if available locally (Python 3.10+)."""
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

    py_exe = python_exe or Path(sys.executable)
    if py_exe.resolve() != Path(sys.executable).resolve():
        # Subprocess check using portable Python if installed
        code = (
            "import os, sys\n"
            "from earth2studio.models import px as e2_px\n"
            "cls_name, dest = sys.argv[1], sys.argv[2]\n"
            "os.environ['EARTH2STUDIO_CACHE'] = dest\n"
            "getattr(e2_px, cls_name).load_default_package()\n"
        )
        for cls_name, label, dest in targets:
            dest.mkdir(parents=True, exist_ok=True)
            res = subprocess.run([str(py_exe), "-c", code, cls_name, str(dest.resolve())], capture_output=True, text=True)
            if res.returncode == 0:
                print(f"[saved] {label} cached in {dest}")
            else:
                print(f"[INFO] Skipping pre-cache for {label} (run after `bash setup_hpc_offline.sh` or place weights in {dest}).")
        return True

    try:
        from earth2studio.models import px as e2_px
    except ImportError as exc:
        print(
            f"[INFO] earth2studio not available in current Python ({exc}). "
            "After running `bash setup_hpc_offline.sh`, weights can be cached into outputs/fcn_cache/ and outputs/pangu_cache/."
        )
        return True

    for cls_name, label, dest in targets:
        dest.mkdir(parents=True, exist_ok=True)
        prev_cache = os.environ.get("EARTH2STUDIO_CACHE")
        os.environ["EARTH2STUDIO_CACHE"] = str(dest.resolve())
        try:
            print(f"[fetch] {label} -> {dest}")
            cls = getattr(e2_px, cls_name)
            cls.load_default_package()
            print(f"[saved] {label} cached in {dest}")
        finally:
            if prev_cache is None:
                os.environ.pop("EARTH2STUDIO_CACHE", None)
            else:
                os.environ["EARTH2STUDIO_CACHE"] = prev_cache
    return True


def verify_graphcast_assets(
    gc_dir: Path,
    selected_models: List[str],
    demo_files: Optional[tuple],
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
        description="Download offline HPC portable Python, wheelhouse, model weights/stats, and optional 2-day demo."
    )
    parser.add_argument(
        "--profile",
        choices=["graphcast", "fourcastnet", "pangu", "all"],
        default=None,
        help="Model family bundle to fetch (default: all)",
    )
    parser.add_argument("--cache-root", type=Path, default=ROOT_DIR / "outputs", help="Root outputs/ cache folder")
    parser.add_argument("--models", type=str, default=None, help="GraphCast indices (0=all, or e.g. 1,3)")
    parser.add_argument("--with-demo", action="store_true", help="Also fetch 2-day 1.0-deg ERA5 CDS demo")
    parser.add_argument("--cds-key", type=str, default=None, help="36-char CDS API key (only needed with --with-demo)")
    parser.add_argument("--skip-wheels", action="store_true", help="Skip building offline wheelhouse/")
    parser.add_argument("--wheel-dir", type=Path, default=ROOT_DIR / "wheelhouse")
    parser.add_argument("--target-os", choices=list(PLATFORM_PRESETS.keys()), default="linux_x86_64")
    parser.add_argument(
        "--python-version",
        default="3.11",
        choices=["3.8", "3.9", "3.10", "3.11", "3.12"],
        help="Target Python version (default: 3.11 with portable Python; 3.8 lacks earth2studio/dinosaur-dycore)",
    )
    parser.add_argument(
        "--no-portable-python",
        action="store_true",
        help="Skip downloading standalone portable Linux Python (python_portable.tar.gz)",
    )
    parser.add_argument("--force-wheels", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--non-interactive", action="store_true", help="Fail fast on missing inputs; never prompt")
    args = parser.parse_args()

    profile = args.profile
    if profile is None:
        if args.non_interactive:
            profile = "all"
        else:
            profile = prompt_choice(
                "Select setup bundle profile:",
                [(k, v["description"]) for k, v in DATA_PROFILES.items()],
                default_key="all",
            )

    py_ver = args.python_version
    with_portable = not args.no_portable_python
    with_demo = args.with_demo
    if not args.non_interactive:
        py_ver = prompt_text(
            "Target HPC Python version (3.11 recommended via portable Python; 3.8 lacks earth2studio)",
            default=py_ver,
        )
        if not args.no_portable_python:
            with_portable = prompt_confirm(
                "Download standalone portable Linux Python (bundles _ctypes/libffi/ssl/modern pip; avoids HPC pip 19.x)?",
                default=True,
            )
        if not with_demo:
            with_demo = prompt_confirm("Also download the 2-day 1.0-deg CDS demo GRIBs?", default=False)

    ok = True
    portable_py_exe: Optional[Path] = None
    if with_portable:
        print("\n=== 1. Downloading Portable Standalone Linux Python ===")
        portable_py_exe = download_portable_python(
            ROOT_DIR / "python_portable.tar.gz",
            ROOT_DIR / "python_portable",
            target_os=args.target_os,
            python_version=py_ver,
            dry_run=args.dry_run,
        )

    if not args.skip_wheels:
        print("\n=== 2. Building Offline Python Wheelhouse (pip + all dependencies) ===")
        download_wheelhouse(
            args.wheel_dir,
            target_os=args.target_os,
            python_version=py_ver,
            python_exe=portable_py_exe,
            force=args.force_wheels,
            dry_run=args.dry_run,
        )

    if profile in ("graphcast", "all"):
        print("\n=== 3. GraphCast Checkpoints & Stats (GCS) ===")
        gc_dir = args.cache_root / "gc_cache"
        selected_models = select_graphcast_models(args.models, non_interactive=args.non_interactive)
        for subpath in selected_models + GCS_STATS_AND_SAMPLE:
            download_url(gcs_url(subpath), gc_dir / Path(subpath).name, dry_run=args.dry_run)

        demo_files = None
        if with_demo:
            print("\n=== 3b. 2-Day ERA5 Demo (CDS) ===")
            demo_files = download_demo_2day(
                gc_dir / "era5_2day",
                dry_run=args.dry_run,
                cds_key=args.cds_key,
                non_interactive=args.non_interactive,
            )

        if not args.dry_run:
            ok = verify_graphcast_assets(gc_dir, selected_models, demo_files) and ok

    if profile in ("fourcastnet", "pangu", "all"):
        print("\n=== 4. FourCastNet / Pangu-Weather Weights ===")
        ok = prefetch_earth2studio_models(
            profile,
            args.cache_root,
            python_exe=portable_py_exe,
            dry_run=args.dry_run,
        ) and ok

    if args.dry_run:
        print("\n[DRY-RUN] Setup bundle plan complete.")
        return 0
    if ok:
        print("\n[PASS] SETUP BUNDLE COMPLETE. Run: bash setup_hpc_offline.sh")
        return 0
    print("\n[WARN] Setup finished with warnings/missing items (see output above).")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
