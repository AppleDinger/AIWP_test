"""Shared helpers for offline HPC download scripts."""

from __future__ import annotations

import getpass
import json
import os
import shutil
import subprocess
import sys
import urllib.parse
import urllib.request
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
GCS_BASE_URL = "https://storage.googleapis.com/dm_graphcast"
GCS_LIST_PARAMS_URL = "https://storage.googleapis.com/storage/v1/b/dm_graphcast/o?prefix=params/"

FALLBACK_MODELS = [
    "params/GraphCast_small - ERA5 1979-2015 - resolution 1.0 - pressure levels 13 - mesh 2to5 - precipitation input and output.npz",
    "params/GraphCast - ERA5 1979-2017 - resolution 0.25 - pressure levels 37 - mesh 2to6 - precipitation input and output.npz",
    "params/GraphCast_operational - ERA5-HRES 1979-2021 - resolution 0.25 - pressure levels 13 - mesh 2to6 - precipitation output only.npz",
]

GCS_STATS_AND_SAMPLE = [
    "stats/diffs_stddev_by_level.nc",
    "stats/mean_by_level.nc",
    "stats/stddev_by_level.nc",
    "dataset/source-era5_date-2022-01-01_res-1.0_levels-13_steps-01.nc",
]

ALL_MONTHS = [f"{m:02d}" for m in range(1, 13)]
ALL_DAYS = [f"{d:02d}" for d in range(1, 32)]
ALL_HOURS = [f"{h:02d}:00" for h in range(24)]
HOURS_6H = ["00:00", "06:00", "12:00", "18:00"]
PRESSURE_LEVELS_13 = [
    "50", "100", "150", "200", "250", "300",
    "400", "500", "600", "700", "850", "925", "1000",
]
PRESSURE_LEVELS_37 = [
    "1", "2", "3", "5", "7", "10", "20", "30", "50", "70",
    "100", "125", "150", "175", "200", "225", "250", "300",
    "350", "400", "450", "500", "550", "600", "650", "700",
    "750", "775", "800", "825", "850", "875", "900", "925",
    "950", "975", "1000",
]
STATIC_VARS = [
    "geopotential",
    "land_sea_mask",
]
SINGLE_VARS = [
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "2m_dewpoint_temperature",
    "2m_temperature",
    "mean_sea_level_pressure",
    "sea_surface_temperature",
    "surface_pressure",
    "total_precipitation",
]
PRESSURE_VARS = [
    "geopotential",
    "specific_humidity",
    "temperature",
    "u_component_of_wind",
    "v_component_of_wind",
    "vertical_velocity",
]
DEMO_SINGLE_VARS = [
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "2m_temperature",
    "mean_sea_level_pressure",
    "total_precipitation",
]
DEMO_PRESSURE_VARS = PRESSURE_VARS


def is_nonempty(path: Path) -> bool:
    return path.exists() and path.stat().st_size > 0


def download_url(url: str, dest: Path, dry_run: bool = False) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if is_nonempty(dest):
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


def list_available_models() -> list[tuple[str, int | None]]:
    """Return list of (gcs_subpath, size_bytes_or_None) for available GraphCast models."""
    try:
        with urllib.request.urlopen(GCS_LIST_PARAMS_URL, timeout=10) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        items = [
            (item["name"], int(item["size"]) if "size" in item else None)
            for item in payload.get("items", [])
            if item.get("name", "").endswith(".npz")
        ]
        if items:
            return items
    except Exception:
        pass
    return [(m, None) for m in FALLBACK_MODELS]


def ensure_cdsapi() -> None:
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


def gui_available() -> bool:
    """Return True if Tkinter can open a display window."""
    if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
        return False
    try:
        import tkinter as tk
        r = tk.Tk()
        r.withdraw()
        r.destroy()
        return True
    except Exception:
        return False


def _validate_cds_key(key: str) -> str:
    key = key.strip()
    if len(key) != 36 or ":" in key:
        raise ValueError(f"Invalid CDS API key (length={len(key)}, expected 36-char UUID without ':').")
    return key


def ensure_cds_credentials(cds_key: str | None = None, allow_prompt: bool = True) -> None:
    cdsapirc_path = Path.home() / ".cdsapirc"
    url = os.environ.get("CDSAPI_URL", "").strip() or "https://cds.climate.copernicus.eu/api"

    if cds_key and cds_key.strip():
        key = _validate_cds_key(cds_key)
        os.environ["CDSAPI_URL"] = url
        os.environ["CDSAPI_KEY"] = key
        return

    env_key = os.environ.get("CDSAPI_KEY", "").strip()
    if env_key:
        _validate_cds_key(env_key)
        os.environ.setdefault("CDSAPI_URL", url)
        return

    if is_nonempty(cdsapirc_path):
        return

    key = _read_dotenv_key(ROOT_DIR / ".env")
    if key:
        key = _validate_cds_key(key)
        os.environ["CDSAPI_URL"] = url
        os.environ["CDSAPI_KEY"] = key
        return

    if not key and allow_prompt and gui_available():
        import tkinter as tk
        from tkinter import simpledialog
        root = tk.Tk()
        root.withdraw()
        key = (
            simpledialog.askstring(
                "CDS API Key",
                "Enter your 36-character CDS API key\n(from https://cds.climate.copernicus.eu/profile):",
                show="*",
                parent=root,
            )
            or ""
        ).strip()
        root.destroy()
    if not key and allow_prompt and sys.stdin.isatty():
        key = getpass.getpass(
            "Enter your CDS API key (from https://cds.climate.copernicus.eu/profile): "
        ).strip()
    if not key:
        raise RuntimeError(
            "Missing CDSAPI_KEY. Pass --cds-key <KEY>, set CDSAPI_KEY env var, or configure ~/.cdsapirc / .env."
        )
    key = _validate_cds_key(key)

    cdsapirc_path.write_text(f"url: {url}\nkey: {key}\n", encoding="utf-8")
    try:
        os.chmod(cdsapirc_path, 0o600)
    except OSError:
        pass
    os.environ["CDSAPI_URL"] = url
    os.environ["CDSAPI_KEY"] = key
    print(f"[setup] Configured {cdsapirc_path}")


def gcs_url(subpath: str) -> str:
    return f"{GCS_BASE_URL}/{urllib.parse.quote(subpath)}"


def resolve_single_grib(datasets_dir: Path, year: int | str, month: int | str) -> Path:
    """Return full-year single-level GRIB if present, else the monthly GRIB path."""
    y_str = str(year)
    yearly = datasets_dir / "single_levels" / f"era5_single_{y_str}.grib"
    if is_nonempty(yearly):
        return yearly
    m_str = f"{int(month):02d}"
    return datasets_dir / "single_levels" / y_str / f"era5_single_{y_str}_{m_str}.grib"


def build_era5_request(
    kind: str,
    year: int | str,
    months: list[str],
    days: list[str] | None = None,
    hours: list[str] | None = None,
    pressure_levels: list[str] | None = None,
    grid: list[str] | None = None,
    variables: list[str] | None = None,
) -> tuple[str, dict]:
    """Build (cds_dataset_name, request_payload) for 6-hourly ERA5 single or pressure levels."""
    if kind not in ("single", "pressure"):
        raise ValueError(f"Unknown ERA5 kind: {kind!r}")

    req: dict = {
        "product_type": ["reanalysis"],
        "variable": variables if variables is not None else (SINGLE_VARS if kind == "single" else PRESSURE_VARS),
        "year": [str(year)],
        "month": months,
        "day": days if days is not None else ALL_DAYS,
        "time": hours if hours is not None else HOURS_6H,
        "data_format": "grib",
        "download_format": "unarchived",
    }
    if grid is not None:
        req["grid"] = grid

    if kind == "single":
        return "reanalysis-era5-single-levels", req

    req["pressure_level"] = pressure_levels if pressure_levels is not None else PRESSURE_LEVELS_13
    return "reanalysis-era5-pressure-levels", req


def build_static_era5_request(grid: list[str] | None = None) -> tuple[str, dict]:
    """Build (cds_dataset_name, request_payload) for static 0.25-deg orography & land-sea mask."""
    return build_era5_request(
        "single",
        2017,
        ["01"],
        days=["01"],
        hours=["00:00"],
        grid=grid,
        variables=STATIC_VARS,
    )


def download_cds_grib(
    client,
    dataset: str,
    request: dict,
    dest: Path,
    dry_run: bool = False,
    action_label: str = "fetch",
) -> bool:
    """Download a CDS GRIB atomically to `dest` via `.grib.part`. Returns True if downloaded."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if is_nonempty(dest):
        print(f"[skip] {dest}")
        return False
    if dry_run:
        print(f"[dry-run] {dataset} -> {dest}")
        return False
    if client is None:
        raise ValueError("cdsapi.Client is required when dry_run=False.")

    part = dest.with_suffix(dest.suffix + ".part")
    print(f"[{action_label}] {dest.name}")
    client.retrieve(dataset, request).download(str(part))
    part.replace(dest)
    print(f"[saved] {dest}")
    return True


def download_demo_2day(
    cache_dir: Path,
    year: str = "2024",
    month: str = "01",
    day1: str = "01",
    day2: str = "02",
    single_grib: Path | None = None,
    press_grib: Path | None = None,
    dry_run: bool = False,
    setup_cds: bool = True,
) -> tuple[Path, Path]:
    """Download 2 global days of 1.0-deg hourly ERA5 from CDS (or reuse cached GRIBs)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    single_path = single_grib or (cache_dir / f"era5_single_{year}_{month}_{day1}_{day2}.grib")
    press_path = press_grib or (cache_dir / f"era5_pressure_{year}_{month}_{day1}_{day2}.grib")

    need_single = not is_nonempty(single_path)
    need_press = not is_nonempty(press_path)

    client = None
    if (need_single or need_press) and not dry_run:
        if setup_cds:
            ensure_cdsapi()
            ensure_cds_credentials()
        import cdsapi
        client = cdsapi.Client()

    ds_s, req_s = build_era5_request(
        "single",
        year,
        [month],
        days=[day1, day2],
        hours=ALL_HOURS,
        grid=["1.0", "1.0"],
        variables=DEMO_SINGLE_VARS,
    )
    download_cds_grib(client, ds_s, req_s, single_path, dry_run=dry_run)

    ds_p, req_p = build_era5_request(
        "pressure", year, [month], days=[day1, day2], grid=["1.0", "1.0"], variables=DEMO_PRESSURE_VARS
    )
    download_cds_grib(client, ds_p, req_p, press_path, dry_run=dry_run)

    return single_path, press_path
