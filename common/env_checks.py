"""Automated prerequisite, version-skew, and hardware-boundary checks for AIWP_test.

Checks:
  1. Runtime & Python version check (targets Python 3.10-3.12 for GPU stacks; Colab-aware).
  2. Virtual environment (.venv) check (automatically skipped on Google Colab).
  3. Library & CUDA skew (xarray<=2026.2.0 + weathernext constraint, jax/torch/onnxruntime GPU).
  4. System/GRIB prerequisites (eccodes, cfgrib, netCDF4, h5netcdf, zarr, ffmpeg).
  5. Optional local low-VRAM Windows warning for full global inference.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import importlib
import importlib.util
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
from typing import List, Optional, Tuple


SUPPORTED_GPU_PY_MINORS = {(3, 10), (3, 11), (3, 12)}
XARRAY_MAX_VERSION = (2026, 2, 0)


def is_colab() -> bool:
    """Return True when executing inside a Google Colab runtime."""
    return (
        "COLAB_RELEASE_TAG" in os.environ
        or "COLAB_GPU" in os.environ
        or "COLAB_BACKEND_VERSION" in os.environ
        or importlib.util.find_spec("google.colab") is not None
    )


@dataclass
class EnvCheckReport:
    ok: bool = True
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    info: List[str] = field(default_factory=list)

    def add_error(self, msg: str) -> None:
        self.ok = False
        self.errors.append(msg)

    def add_warning(self, msg: str) -> None:
        self.warnings.append(msg)

    def add_info(self, msg: str) -> None:
        self.info.append(msg)

    def print_summary(self, title: str = "Environment Check") -> None:
        print(f"\n=== {title} ===")
        for line in self.info:
            print(f"  [INFO] {line}")
        for line in self.warnings:
            print(f"  [WARN] {line}")
        for line in self.errors:
            print(f"  [FAIL] {line}")
        status = "PASS" if self.ok else "FAIL"
        print(f"=== Result: {status} ({len(self.errors)} error(s), {len(self.warnings)} warning(s)) ===\n")


def _parse_version_tuple(ver_str: str) -> Tuple[int, ...]:
    nums = [int(p) for p in re.findall(r"\d+", ver_str)[:3]]
    while len(nums) < 3:
        nums.append(0)
    return tuple(nums)


def is_venv_active() -> bool:
    return bool(os.environ.get("VIRTUAL_ENV")) or (sys.prefix != getattr(sys, "base_prefix", sys.prefix))


def detect_nvidia_gpus() -> List[Tuple[str, float]]:
    """Return list of (gpu_name, total_vram_gb) via nvidia-smi."""
    if shutil.which("nvidia-smi") is None:
        return []
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        gpus: List[Tuple[str, float]] = []
        for line in res.stdout.splitlines():
            if "," not in line:
                continue
            name, mb_str = [p.strip() for p in line.rsplit(",", 1)]
            try:
                vram_gb = float(mb_str) / 1024.0
            except ValueError:
                vram_gb = 0.0
            gpus.append((name, round(vram_gb, 2)))
        return gpus
    except Exception:
        return []


def detect_system_ram_gb() -> Optional[float]:
    """Detect total physical RAM in GB (Windows & Linux)."""
    try:
        if sys.platform.startswith("win"):
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return round(stat.ullTotalPhys / (1024.0 ** 3), 2)
        else:
            meminfo = Path("/proc/meminfo")
            if meminfo.exists():
                for line in meminfo.read_text(encoding="utf-8").splitlines():
                    if line.startswith("MemTotal:"):
                        kb = int(line.split()[1])
                        return round(kb / (1024.0 ** 2), 2)
    except Exception:
        pass
    return None


def check_python_version(
    report: EnvCheckReport,
    mode: str,
    target_python: Optional[str] = None,
) -> None:
    """Validate host or target Python version against runtime requirements."""
    if target_python:
        parts = [int(p) for p in target_python.split(".")[:2]]
        ver_tuple = (parts[0], parts[1])
        ver_label = f"target Python {target_python}"
    else:
        ver_tuple = (sys.version_info.major, sys.version_info.minor)
        ver_label = f"Python {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"

    report.add_info(f"Runtime mode='{mode}' | {ver_label} | OS={platform.system()} ({platform.machine()})")

    if mode == "datasets":
        if ver_tuple < (3, 8):
            report.add_error(f"{ver_label} is too old for cdsapi; use Python >= 3.8.")
        return

    if ver_tuple >= (3, 13):
        msg = (
            f"{ver_label} detected: Python 3.13/3.14+ lacks prebuilt wheels for some jax/graphcast/weathernext stacks. "
            "Target Python 3.10-3.12 (recommended: 3.11) for GPU model inference."
        )
        if mode in ("linux_gpu_build", "linux_gpu_run"):
            report.add_error(msg)
        else:
            report.add_warning(msg)
    elif ver_tuple not in SUPPORTED_GPU_PY_MINORS:
        if mode in ("linux_gpu_build", "linux_gpu_run", "colab"):
            report.add_warning(
                f"{ver_label} is outside the primary Python 3.10-3.12 GPU target."
            )


def check_xarray_and_weathernext(report: EnvCheckReport) -> None:
    """Enforce xarray<=2026.2.0 compatibility guard (required by weathernext/graphcast)."""
    try:
        import xarray as xr
        xr_ver = getattr(xr, "__version__", "0.0.0")
        report.add_info(f"xarray=={xr_ver}")
        if _parse_version_tuple(xr_ver) > XARRAY_MAX_VERSION:
            report.add_error(
                f"xarray=={xr_ver} exceeds <=2026.2.0 constraint required by weathernext/graphcast. "
                "Pin `xarray<=2026.2.0`."
            )
    except ImportError as exc:
        report.add_error(f"Missing xarray ({exc}).")
        return

    try:
        import weathernext  # noqa: F401
        wn_ver = getattr(weathernext, "__version__", "installed")
        report.add_info(f"weathernext=={wn_ver}")
    except ImportError:
        report.add_info("weathernext not installed (standard `graphcast` package will be used if installed).")


def check_system_prereqs(
    report: EnvCheckReport,
    require_grib: bool = True,
    require_netcdf: bool = True,
    require_ffmpeg: bool = False,
) -> None:
    """Check eccodes, cfgrib, netCDF4, h5netcdf, zarr, and ffmpeg."""
    if require_grib:
        for mod in ("eccodes", "cfgrib"):
            try:
                m = importlib.import_module(mod)
                ver = getattr(m, "__version__", "installed")
                report.add_info(f"{mod}=={ver}")
            except Exception as exc:
                report.add_error(
                    f"GRIB dependency `{mod}` failed to import ({exc}). "
                    "Ensure `eccodes` C library and `cfgrib` are installed in the active .venv."
                )

    if require_netcdf:
        nc_ok = False
        for mod in ("netCDF4", "h5netcdf"):
            try:
                m = importlib.import_module(mod)
                ver = getattr(m, "__version__", "installed")
                report.add_info(f"{mod}=={ver}")
                nc_ok = True
            except Exception as exc:
                report.add_warning(f"Optional NetCDF backend `{mod}` unavailable ({exc}).")
        if not nc_ok:
            report.add_error("Neither `netCDF4` nor `h5netcdf` is importable; cannot read/write forecast.nc.")

    try:
        import zarr
        report.add_info(f"zarr=={getattr(zarr, '__version__', 'installed')}")
    except ImportError:
        report.add_info("zarr not installed (optional; NetCDF4 forecast.nc is used by default).")

    ffmpeg_path = shutil.which("ffmpeg")
    if ffmpeg_path:
        report.add_info(f"ffmpeg found at {ffmpeg_path} (MP4 animations enabled)")
    else:
        msg = "ffmpeg not found in PATH; rolling animations will fall back to GIF via Pillow."
        if require_ffmpeg:
            report.add_error(msg)
        else:
            report.add_warning(msg)


def check_cuda_skew(report: EnvCheckReport, expected_cuda: Optional[str] = None) -> None:
    """Check JAX/PyTorch/ONNX Runtime GPU backend availability."""
    if sys.platform.startswith("win"):
        report.add_info(
            "Windows host detected: run heavy global 0.25-deg model inference on Google Colab via VS Code Colab extension."
        )
        return

    gpus = detect_nvidia_gpus()
    if gpus:
        report.add_info("Detected NVIDIA GPUs: " + ", ".join(f"{n} ({v} GB)" for n, v in gpus))
    else:
        report.add_warning("No NVIDIA GPU detected via nvidia-smi (CPU fallback will be used).")

    try:
        import jax
        devs = [str(d) for d in jax.devices()]
        report.add_info(f"jax=={jax.__version__} devices={devs}")
        if gpus and not any("cuda" in d.lower() or "gpu" in d.lower() for d in devs):
            report.add_warning(
                "NVIDIA GPU present but JAX initialized on CPU only. Verify Colab GPU runtime is connected."
            )
    except ImportError:
        report.add_info("jax not installed in this environment.")

    try:
        import torch
        cuda_ok = torch.cuda.is_available()
        report.add_info(f"torch=={torch.__version__} cuda_available={cuda_ok}")
        if gpus and not cuda_ok:
            report.add_warning("NVIDIA GPU present but PyTorch CUDA is unavailable.")
    except ImportError:
        report.add_info("torch not installed in this environment.")

    try:
        import onnxruntime as ort
        report.add_info(f"onnxruntime=={ort.__version__} providers={ort.get_available_providers()}")
    except ImportError:
        report.add_info("onnxruntime not installed in this environment.")

    if expected_cuda:
        report.add_info(f"Expected CUDA target: {expected_cuda}")


def guard_windows_gpu_memory(
    report: EnvCheckReport,
    min_vram_gb: float = 12.0,
    min_ram_gb: float = 24.0,
    allow_override: bool = False,
    strict: bool = False,
) -> None:
    """Warn Windows local machines (e.g. 8 GB VRAM / 16 GB RAM) against running heavy global GPU runs locally."""
    if not sys.platform.startswith("win"):
        return

    gpus = detect_nvidia_gpus()
    ram_gb = detect_system_ram_gb()
    if ram_gb is not None:
        report.add_info(f"Windows system RAM: {ram_gb:.1f} GB")
    if gpus:
        report.add_info("Windows GPU(s): " + ", ".join(f"{n} ({v} GB VRAM)" for n, v in gpus))
        max_vram = max(v for _, v in gpus)
        if max_vram < min_vram_gb:
            msg = (
                f"Windows GPU has {max_vram:.1f} GB VRAM (< {min_vram_gb:.0f} GB required for full global 0.25-deg GraphCast). "
                "Connect VS Code to Google Colab (`colab/AIWP_Colab_Runner.ipynb`) for full global inference."
            )
            if strict and not allow_override:
                report.add_error(msg)
            else:
                report.add_warning(msg)
    if ram_gb is not None and ram_gb < min_ram_gb:
        msg = (
            f"Windows system RAM is {ram_gb:.1f} GB (< {min_ram_gb:.0f} GB recommended for global 0.25-deg arrays). "
            "Avoid loading full global multi-day 37-level cubes locally; run inference on Google Colab."
        )
        if strict and not allow_override:
            report.add_error(msg)
        else:
            report.add_warning(msg)


def run_env_checks(
    mode: str = "colab",
    target_python: Optional[str] = None,
    require_venv: bool = True,
    strict_windows_hardware: bool = False,
    allow_unsafe_vram: bool = False,
    expected_cuda: Optional[str] = None,
) -> EnvCheckReport:
    report = EnvCheckReport()

    if require_venv and mode not in ("datasets", "colab"):
        if is_venv_active():
            report.add_info(f"Virtual environment active: {sys.prefix}")
        else:
            report.add_warning(
                "No .venv active! Activate `.venv` first (`source .venv/bin/activate` on Linux or `.\\.venv\\Scripts\\Activate.ps1` on Windows)."
            )
    elif mode == "colab":
        report.add_info(f"Colab runtime Python: {sys.executable}")

    check_python_version(report, mode=mode, target_python=target_python)

    if mode == "datasets":
        try:
            import cdsapi
            report.add_info(f"cdsapi=={getattr(cdsapi, '__version__', 'installed')}")
        except ImportError:
            report.add_warning("cdsapi not installed yet. Run: pip install -r requirements-datasets.txt")
        return report

    if mode != "linux_gpu_build":
        check_xarray_and_weathernext(report)
        check_system_prereqs(report, require_grib=True, require_netcdf=True, require_ffmpeg=False)

    check_cuda_skew(report, expected_cuda=expected_cuda)

    if mode == "windows_local":
        guard_windows_gpu_memory(
            report,
            allow_override=allow_unsafe_vram,
            strict=strict_windows_hardware,
        )

    return report


def main() -> int:
    default_mode = "colab" if is_colab() else ("windows_local" if sys.platform.startswith("win") else "linux_gpu_run")
    parser = argparse.ArgumentParser(description="Run AIWP_test prerequisite and version-skew checks.")
    parser.add_argument(
        "--mode",
        choices=["datasets", "colab", "windows_local", "linux_gpu_build", "linux_gpu_run"],
        default=default_mode,
    )
    parser.add_argument("--target-python", type=str, default=None, help="Target Python version (e.g. 3.11) for GPU checks")
    parser.add_argument("--expected-cuda", type=str, default=None, help="Probed CUDA target (cuda12 or cuda13)")
    parser.add_argument("--no-venv-check", action="store_true")
    parser.add_argument("--strict-windows-hardware", action="store_true")
    parser.add_argument("--allow-unsafe-vram", action="store_true")
    args = parser.parse_args()

    report = run_env_checks(
        mode=args.mode,
        target_python=args.target_python,
        require_venv=not args.no_venv_check,
        strict_windows_hardware=args.strict_windows_hardware,
        allow_unsafe_vram=args.allow_unsafe_vram,
        expected_cuda=args.expected_cuda,
    )
    report.print_summary(title=f"AIWP_test Pre-Flight ({args.mode})")
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
