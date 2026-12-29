"""Verify that all air-gapped HPC bundle artifacts exist and are non-empty before transfer."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from common.download_common import FALLBACK_MODELS, GCS_STATS_AND_SAMPLE, is_nonempty


def verify_bundle(
    root_dir: Path = ROOT_DIR,
    cache_root: Path | None = None,
    wheel_dir: Path | None = None,
    datasets_dir: Path | None = None,
) -> bool:
    c_root = cache_root or (root_dir / "outputs")
    w_dir = wheel_dir or (root_dir / "wheelhouse")
    d_dir = datasets_dir or (root_dir / "datasets")

    errors: list[str] = []
    warnings: list[str] = []
    info: list[str] = []

    # 1. Portable Python
    tar_p = root_dir / "python_portable.tar.gz"
    dir_p = root_dir / "python_portable" / "bin" / "python3"
    if is_nonempty(tar_p):
        info.append(f"python_portable.tar.gz ({tar_p.stat().st_size / (1024 ** 2):.1f} MB)")
    elif dir_p.exists():
        info.append("python_portable/ directory present")
    else:
        warnings.append("python_portable.tar.gz not found (HPC must have system Python 3.10-3.12).")

    # 2. Wheelhouse
    whls = list(w_dir.glob("*.whl")) if w_dir.exists() else []
    if not whls:
        errors.append(f"No *.whl files found in {w_dir}.")
    else:
        info.append(f"wheelhouse/: {len(whls)} wheel(s)")
        for required_prefix in ("pip-", "xarray-", "cfgrib-", "eccodes-", "jax", "torch-", "earth2studio-"):
            if not any(w.name.lower().startswith(required_prefix) for w in whls):
                warnings.append(f"wheelhouse/ missing wheel starting with '{required_prefix}'")

    # 3. GraphCast cache
    gc_dir = c_root / "gc_cache"
    for s in GCS_STATS_AND_SAMPLE:
        p = gc_dir / Path(s).name
        if not is_nonempty(p):
            errors.append(f"Missing GraphCast stats/sample: {p}")
    gc_ckpts = [gc_dir / Path(m).name for m in FALLBACK_MODELS if is_nonempty(gc_dir / Path(m).name)]
    if not gc_ckpts:
        errors.append(f"No GraphCast .npz checkpoints found in {gc_dir}.")
    else:
        info.append(f"gc_cache/: {len(gc_ckpts)} checkpoint(s) + stats verified")

    # 4. FourCastNet & Pangu cache
    fcn_dir = c_root / "fcn_cache"
    if fcn_dir.exists() and any(p.is_file() and p.stat().st_size > 0 for p in fcn_dir.rglob("*")):
        info.append("fcn_cache/: FourCastNet weights present")
    else:
        warnings.append("fcn_cache/ is empty (FourCastNet weights not cached yet; pass `--prefetch-e2s`).")

    pangu_dir = c_root / "pangu_cache"
    p24 = list(pangu_dir.rglob("pangu_weather_24.onnx")) if pangu_dir.exists() else []
    p6 = list(pangu_dir.rglob("pangu_weather_6.onnx")) if pangu_dir.exists() else []
    if p24 and p6:
        info.append("pangu_cache/: Pangu 24h & 6h ONNX models present")
    else:
        warnings.append("pangu_cache/ missing pangu_weather_24.onnx and/or pangu_weather_6.onnx (pass `--prefetch-e2s` or import external Pangu .nc).")

    # 5. Datasets
    if d_dir.exists():
        n_single = len(list((d_dir / "single_levels").rglob("*.grib"))) if (d_dir / "single_levels").exists() else 0
        n_press = len(list((d_dir / "pressure_levels").rglob("*.grib"))) if (d_dir / "pressure_levels").exists() else 0
        has_static = is_nonempty(d_dir / "era5_static_025.grib")
        info.append(f"datasets/: static={has_static}, single_gribs={n_single}, pressure_gribs={n_press}")
        if n_single == 0 or n_press == 0:
            warnings.append("datasets/ has 0 complete single/pressure GRIBs (run `python common/submit_cds_year.py` before air-gapped transfer).")
    else:
        warnings.append("datasets/ folder does not exist yet (run `python common/submit_cds_year.py` first).")

    print("\n=== Air-Gapped HPC Bundle Verification ===")
    for item in info:
        print(f"  [OK]   {item}")
    for w in warnings:
        print(f"  [WARN] {w}")
    for e in errors:
        print(f"  [FAIL] {e}")
    ok = len(errors) == 0
    print(f"=== Result: {'PASS' if ok else 'FAIL'} ({len(errors)} error(s), {len(warnings)} warning(s)) ===\n")
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify offline air-gapped HPC bundle completeness.")
    parser.add_argument("--cache-root", type=Path, default=ROOT_DIR / "outputs")
    parser.add_argument("--wheel-dir", type=Path, default=ROOT_DIR / "wheelhouse")
    parser.add_argument("--datasets-dir", type=Path, default=ROOT_DIR / "datasets")
    args = parser.parse_args()
    return 0 if verify_bundle(ROOT_DIR, args.cache_root, args.wheel_dir, args.datasets_dir) else 1


if __name__ == "__main__":
    raise SystemExit(main())
