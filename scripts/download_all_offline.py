"""One-shot offline bundle downloader and completeness verifier for HPC transfer.

Downloads everything needed to run AIWP_test on an air-gapped HPC:
  1. Python wheelhouse (requirements.txt + gcsfs, dm-haiku, jax, weathernext)
  2. GraphCast_small weights, normalization stats, and sample template (GCS)
  3. 2-day 1.0-deg ERA5 demo GRIBs (CDS)
  4. 10-year (2017-2026) ERA5 tuning archive (CDS, via ingest_era5.py)

All steps are idempotent: existing non-empty files are skipped to save bandwidth,
and downloads write to `.part` temporary files before atomic rename.
At the end, a verification check confirms all expected files exist and are non-empty.
"""

from __future__ import annotations

import argparse
import getpass
import os
import shutil
import subprocess
import sys
import urllib.parse
import urllib.request
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "scripts"))

GCS_BASE_URL = "https://storage.googleapis.com/dm_graphcast"
CKPT_NAME = (
    "GraphCast_small - ERA5 1979-2015 - resolution 1.0 - "
    "pressure levels 13 - mesh 2to5 - precipitation input and output.npz"
)
SAMPLE_NC = "source-era5_date-2022-01-01_res-1.0_levels-13_steps-01.nc"
GCS_ASSETS = [
    f"params/{CKPT_NAME}",
    "stats/diffs_stddev_by_level.nc",
    "stats/mean_by_level.nc",
    "stats/stddev_by_level.nc",
    f"dataset/{SAMPLE_NC}",
]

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


def _is_nonempty(path: Path) -> bool:
    return path.exists() and path.stat().st_size > 0


def _download_url(url: str, dest: Path, dry_run: bool = False) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if _is_nonempty(dest):
        print(f"[skip] {dest}")
        return
    if dry_run:
        print(f"[dry-run] {url} -> {dest}")
        return
    part = dest.with_suffix(dest.suffix + ".part")
    print(f"[fetch] {dest.name}")
    with urllib.request.urlopen(url) as resp, part.open("wb") as out:
        shutil.copyfileobj(resp, out, length=1024 * 1024)
    part.replace(dest)
    print(f"[saved] {dest}")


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


def download_gcs_assets(cache_dir: Path, dry_run: bool = False) -> list[Path]:
    paths: list[Path] = []
    for subpath in GCS_ASSETS:
        dest = cache_dir / Path(subpath).name
        url = f"{GCS_BASE_URL}/{urllib.parse.quote(subpath)}"
        _download_url(url, dest, dry_run=dry_run)
        paths.append(dest)
    return paths


def _ensure_cdsapi() -> None:
    try:
        import cdsapi  # noqa: F401
    except ImportError:
        print("[setup] Installing cdsapi for CDS downloads...")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "cdsapi>=0.7.0"], check=True)


def _read_dotenv_key(env_path: Path, var_name: str = "CDSAPI_KEY") -> str | None:
    if not env_path.exists():
        return None
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        if k.strip() == var_name:
            return v.strip().strip("'\"").strip() or None
    return None


def _ensure_cds_credentials() -> None:
    cdsapirc_path = Path.home() / ".cdsapirc"
    url = os.environ.get("CDSAPI_URL", "").strip() or "https://cds.climate.copernicus.eu/api"

    if os.environ.get("CDSAPI_KEY", "").strip():
        return
    if _is_nonempty(cdsapirc_path):
        return

    key = _read_dotenv_key(ROOT_DIR / ".env")
    if not key:
        key = getpass.getpass(
            "Enter your CDS API key (from https://cds.climate.copernicus.eu/profile): "
        ).strip()
    if not key:
        raise RuntimeError("Missing CDSAPI_KEY. Set CDSAPI_KEY in .env / ~/.cdsapirc or enter it when prompted.")
    if len(key) != 36 or ":" in key:
        raise ValueError(f"Invalid CDS API key (length={len(key)}, expected 36-char UUID without ':').")

    cdsapirc_path.write_text(f"url: {url}\nkey: {key}\n", encoding="utf-8")
    try:
        os.chmod(cdsapirc_path, 0o600)
    except OSError:
        pass
    os.environ["CDSAPI_URL"] = url
    os.environ["CDSAPI_KEY"] = key
    print(f"[setup] Configured {cdsapirc_path}")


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

    need_single = not _is_nonempty(single_path)
    need_press = not _is_nonempty(press_path)

    client = None
    if (need_single or need_press) and not dry_run:
        _ensure_cdsapi()
        _ensure_cds_credentials()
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


def verify_all(
    wheel_dir: Path,
    cache_dir: Path,
    start_year: int,
    end_year: int,
    demo_year: str = "2024",
    demo_month: str = "01",
    demo_day1: str = "01",
    demo_day2: str = "02",
    skip_10yr: bool = False,
) -> bool:
    missing: list[str] = []

    wheels = list(wheel_dir.glob("*.whl")) if wheel_dir.exists() else []
    if not wheels:
        missing.append(f"{wheel_dir}/*.whl (no Python wheels found)")

    for subpath in GCS_ASSETS:
        p = cache_dir / Path(subpath).name
        if not _is_nonempty(p):
            missing.append(str(p))

    demo_files = [
        cache_dir / "era5_2day" / f"era5_single_{demo_year}_{demo_month}_{demo_day1}_{demo_day2}.grib",
        cache_dir / "era5_2day" / f"era5_pressure_{demo_year}_{demo_month}_{demo_day1}_{demo_day2}.grib",
    ]
    for p in demo_files:
        if not _is_nonempty(p):
            missing.append(str(p))

    if not skip_10yr:
        datasets_dir = ROOT_DIR / "datasets"
        for year in range(start_year, end_year + 1):
            sp = datasets_dir / "single_levels" / f"era5_single_{year}.grib"
            if not _is_nonempty(sp):
                missing.append(str(sp))
            for m in range(1, 13):
                pp = datasets_dir / "pressure_levels" / str(year) / f"era5_pressure_{year}_{m:02d}.grib"
                if not _is_nonempty(pp):
                    missing.append(str(pp))

    if missing:
        print(f"\n[FAIL] Missing or empty artifacts ({len(missing)}):")
        for item in missing[:25]:
            print(f"  - {item}")
        if len(missing) > 25:
            print(f"  ... and {len(missing) - 25} more.")
        return False

    print("\n[PASS] ALL DOWNLOADS COMPLETE")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Download all offline HPC dependencies, model files, and ERA5 data.")
    parser.add_argument("--wheel-dir", type=Path, default=ROOT_DIR / "wheelhouse")
    parser.add_argument("--cache-dir", type=Path, default=ROOT_DIR / "outputs" / "gc_cache")
    parser.add_argument("--jax-target", type=str, default="jax[cuda12]", help="e.g. jax[cuda12] or jax[cpu]")
    parser.add_argument("--start-year", type=int, default=2017)
    parser.add_argument("--end-year", type=int, default=2026)
    parser.add_argument("--force-wheels", action="store_true")
    parser.add_argument("--skip-10yr", action="store_true", help="Skip 10-year ERA5 download (demo + model + wheels only)")
    parser.add_argument("--dry-run", action="store_true", help="Print planned downloads without fetching")
    args = parser.parse_args()

    print("=== 1/4 Building offline Python wheelhouse ===")
    download_wheelhouse(args.wheel_dir, jax_target=args.jax_target, force=args.force_wheels, dry_run=args.dry_run)

    print("\n=== 2/4 Downloading GraphCast_small weights & stats (GCS) ===")
    download_gcs_assets(args.cache_dir, dry_run=args.dry_run)

    print("\n=== 3/4 Downloading 2-day 1.0-deg ERA5 demo dataset (CDS) ===")
    download_demo_2day(args.cache_dir, dry_run=args.dry_run)

    if not args.skip_10yr:
        print(f"\n=== 4/4 Downloading 10-year ERA5 tuning archive ({args.start_year}-{args.end_year}, CDS) ===")
        if args.dry_run:
            try:
                from ingest_era5 import ingest_era5_yearly
                ingest_era5_yearly(start_year=args.start_year, end_year=args.end_year, dry_run=True)
            except ImportError:
                print(f"[dry-run] ingest_era5_yearly({args.start_year}..{args.end_year}) -> datasets/single_levels & datasets/pressure_levels")
        else:
            _ensure_cdsapi()
            _ensure_cds_credentials()
            from ingest_era5 import ingest_era5_yearly
            ingest_era5_yearly(start_year=args.start_year, end_year=args.end_year, dry_run=False)
    else:
        print("\n=== 4/4 Skipping 10-year ERA5 archive (--skip-10yr) ===")

    if args.dry_run:
        print("\n[DRY-RUN] Planned download list complete.")
        return 0

    ok = verify_all(
        wheel_dir=args.wheel_dir,
        cache_dir=args.cache_dir,
        start_year=args.start_year,
        end_year=args.end_year,
        skip_10yr=args.skip_10yr,
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
