"""Download Python wheelhouse, GraphCast models/stats, and 2-day demo ERA5 data.

Intended to run FIRST so the environment, models, and 2-day forecast demo
can be transferred to the offline HPC before downloading large multi-year ERA5 archives.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from download_common import (
    GCS_STATS_AND_SAMPLE,
    ROOT_DIR,
    download_url,
    ensure_cds_credentials,
    ensure_cdsapi,
    gcs_url,
    is_nonempty,
    list_available_models,
)

CDS_DEMO_SINGLE_VARS = [
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "2m_temperature",
    "mean_sea_level_pressure",
    "total_precipitation",
]
CDS_DEMO_PRESSURE_VARS = [
    "geopotential",
    "specific_humidity",
    "temperature",
    "u_component_of_wind",
    "v_component_of_wind",
    "vertical_velocity",
]
PRESSURE_LEVELS_13 = [
    "50", "100", "150", "200", "250", "300",
    "400", "500", "600", "700", "850", "925", "1000",
]
ALL_HOURS = [f"{h:02d}:00" for h in range(24)]


def download_wheelhouse(
    wheel_dir: Path,
    jax_target: str = "jax[cuda12]",
    force: bool = False,
    dry_run: bool = False,
) -> None:
    wheel_dir.mkdir(parents=True, exist_ok=True)
    marker = wheel_dir / ".wheels_complete"
    if marker.exists() and not force:
        print(f"[skip] Wheelhouse already built ({wheel_dir})")
        return

    cmds = [
        [sys.executable, "-m", "pip", "wheel", "--wheel-dir", str(wheel_dir), "-r", str(ROOT_DIR / "requirements.txt")],
        [
            sys.executable,
            "-m",
            "pip",
            "wheel",
            "--wheel-dir",
            str(wheel_dir),
            "gcsfs",
            "dm-haiku",
            jax_target,
            "git+https://github.com/google-deepmind/graphcast.git",
        ],
    ]
    for cmd in cmds:
        if dry_run:
            print(f"[dry-run] {' '.join(cmd)}")
        else:
            print(f"[wheel] {' '.join(cmd)}")
            subprocess.run(cmd, check=True)

    if not dry_run:
        marker.write_text("ok\n", encoding="utf-8")


def select_models(models_arg: str | None) -> list[str]:
    available = list_available_models()
    print("\nAvailable GraphCast models (gs://dm_graphcast/params/):")
    print("  0) ALL available models")
    for idx, (subpath, size_bytes) in enumerate(available, start=1):
        name = Path(subpath).name
        size_str = f" ({size_bytes / (1024 ** 2):.1f} MB)" if size_bytes else ""
        print(f"  {idx}) {name}{size_str}")

    if models_arg is None:
        raw = input("\nSelect model(s) [0 for all, or comma-separated numbers like 1,2] (default: 0): ").strip()
        if not raw:
            raw = "0"
    else:
        raw = models_arg.strip()

    tokens = [t.strip() for t in raw.split(",") if t.strip()]
    if "0" in tokens:
        return [subpath for subpath, _ in available]

    chosen: list[str] = []
    for tok in tokens:
        if not tok.isdigit():
            raise ValueError(f"Invalid selection: {tok!r}")
        i = int(tok)
        if i < 1 or i > len(available):
            raise ValueError(f"Selection out of range: {i} (valid: 0..{len(available)})")
        subpath = available[i - 1][0]
        if subpath not in chosen:
            chosen.append(subpath)
    return chosen


def download_demo_2day(
    cache_dir: Path,
    year: str = "2024",
    month: str = "01",
    day1: str = "01",
    day2: str = "02",
    dry_run: bool = False,
) -> list[Path]:
    era5_dir = cache_dir / "era5_2day"
    era5_dir.mkdir(parents=True, exist_ok=True)
    single_path = era5_dir / f"era5_single_{year}_{month}_{day1}_{day2}.grib"
    press_path = era5_dir / f"era5_pressure_{year}_{month}_{day1}_{day2}.grib"

    need_single = not is_nonempty(single_path)
    need_press = not is_nonempty(press_path)

    client = None
    if (need_single or need_press) and not dry_run:
        ensure_cdsapi()
        ensure_cds_credentials()
        import cdsapi
        client = cdsapi.Client()

    if need_single:
        if dry_run:
            print(f"[dry-run] CDS single-level 2-day -> {single_path}")
        else:
            part = single_path.with_suffix(".grib.part")
            print(f"[fetch] {single_path.name}")
            client.retrieve(
                "reanalysis-era5-single-levels",
                {
                    "product_type": ["reanalysis"],
                    "variable": CDS_DEMO_SINGLE_VARS,
                    "year": [year],
                    "month": [month],
                    "day": [day1, day2],
                    "time": ALL_HOURS,
                    "grid": ["1.0", "1.0"],
                    "data_format": "grib",
                    "download_format": "unarchived",
                },
            ).download(str(part))
            part.replace(single_path)
            print(f"[saved] {single_path}")
    else:
        print(f"[skip] {single_path}")

    if need_press:
        if dry_run:
            print(f"[dry-run] CDS pressure-level 2-day -> {press_path}")
        else:
            part = press_path.with_suffix(".grib.part")
            print(f"[fetch] {press_path.name}")
            client.retrieve(
                "reanalysis-era5-pressure-levels",
                {
                    "product_type": ["reanalysis"],
                    "variable": CDS_DEMO_PRESSURE_VARS,
                    "year": [year],
                    "month": [month],
                    "day": [day1, day2],
                    "time": ALL_HOURS,
                    "pressure_level": PRESSURE_LEVELS_13,
                    "grid": ["1.0", "1.0"],
                    "data_format": "grib",
                    "download_format": "unarchived",
                },
            ).download(str(part))
            part.replace(press_path)
            print(f"[saved] {press_path}")
    else:
        print(f"[skip] {press_path}")

    return [single_path, press_path]


def verify_setup(wheel_dir: Path, cache_dir: Path, selected_models: list[str], demo_files: list[Path]) -> bool:
    missing: list[str] = []
    if not list(wheel_dir.glob("*.whl")):
        missing.append(f"{wheel_dir}/*.whl")
    for subpath in selected_models + GCS_STATS_AND_SAMPLE:
        p = cache_dir / Path(subpath).name
        if not is_nonempty(p):
            missing.append(str(p))
    for p in demo_files:
        if not is_nonempty(p):
            missing.append(str(p))

    if missing:
        print(f"\n[FAIL] Missing or empty setup artifacts ({len(missing)}):")
        for m in missing:
            print(f"  - {m}")
        return False

    print("\n[PASS] ALL SETUP DOWNLOADS COMPLETE")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Download Python wheels, GraphCast models/stats, and 2-day ERA5 demo.")
    parser.add_argument("--wheel-dir", type=Path, default=ROOT_DIR / "wheelhouse")
    parser.add_argument("--cache-dir", type=Path, default=ROOT_DIR / "outputs" / "gc_cache")
    parser.add_argument("--jax-target", type=str, default="jax[cuda12]", help="e.g. jax[cuda12] or jax[cpu]")
    parser.add_argument("--models", type=str, default=None, help="0 for all, or comma-separated indices (e.g. 1,2)")
    parser.add_argument("--force-wheels", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    print("=== 1/4 Building offline Python wheelhouse ===")
    download_wheelhouse(args.wheel_dir, jax_target=args.jax_target, force=args.force_wheels, dry_run=args.dry_run)

    print("\n=== 2/4 Downloading GraphCast model(s) & normalization stats (GCS) ===")
    selected_models = select_models(args.models)
    for subpath in selected_models + GCS_STATS_AND_SAMPLE:
        download_url(gcs_url(subpath), args.cache_dir / Path(subpath).name, dry_run=args.dry_run)

    print("\n=== 3/4 Downloading 2-day 1.0-deg ERA5 demo dataset (CDS) ===")
    demo_files = download_demo_2day(args.cache_dir, dry_run=args.dry_run)

    if args.dry_run:
        print("\n[DRY-RUN] Setup bundle plan complete.")
        return 0

    print("\n=== 4/4 Verifying setup downloads ===")
    return 0 if verify_setup(args.wheel_dir, args.cache_dir, selected_models, demo_files) else 1


if __name__ == "__main__":
    raise SystemExit(main())
