"""Shared helpers for independent dataset downloads, terminal prompts, and CDS credentials.

Intentionally uses ONLY Python stdlib (plus `cdsapi` on demand) so dataset download
scripts can run immediately after `git clone` without installing ML/GRIB stacks.
"""

from __future__ import annotations

import datetime as dt
import getpass
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Callable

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

DEFAULT_YEARS = list(range(2017, 2027))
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

SINGLE_VARS_GRAPHCAST = [
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "2m_dewpoint_temperature",
    "2m_temperature",
    "mean_sea_level_pressure",
    "sea_surface_temperature",
    "surface_pressure",
    "total_precipitation",
]
SINGLE_VARS_FCN = [
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "100m_u_component_of_wind",
    "100m_v_component_of_wind",
    "2m_temperature",
    "mean_sea_level_pressure",
    "surface_pressure",
    "total_column_water_vapour",
]
SINGLE_VARS_PANGU = [
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "2m_temperature",
    "mean_sea_level_pressure",
]
SINGLE_VARS = [
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "100m_u_component_of_wind",
    "100m_v_component_of_wind",
    "2m_dewpoint_temperature",
    "2m_temperature",
    "mean_sea_level_pressure",
    "sea_surface_temperature",
    "surface_pressure",
    "total_precipitation",
    "total_column_water_vapour",
]

PRESSURE_VARS_GRAPHCAST = [
    "geopotential",
    "specific_humidity",
    "temperature",
    "u_component_of_wind",
    "v_component_of_wind",
    "vertical_velocity",
]
PRESSURE_VARS_FCN = [
    "geopotential",
    "relative_humidity",
    "specific_humidity",
    "temperature",
    "u_component_of_wind",
    "v_component_of_wind",
]
PRESSURE_VARS_PANGU = [
    "geopotential",
    "specific_humidity",
    "temperature",
    "u_component_of_wind",
    "v_component_of_wind",
]
PRESSURE_VARS = [
    "geopotential",
    "relative_humidity",
    "specific_humidity",
    "temperature",
    "u_component_of_wind",
    "v_component_of_wind",
    "vertical_velocity",
]

STATIC_VARS = [
    "geopotential",
    "land_sea_mask",
]

DEMO_SINGLE_VARS = [
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "2m_temperature",
    "mean_sea_level_pressure",
    "total_precipitation",
]
DEMO_PRESSURE_VARS = PRESSURE_VARS_GRAPHCAST

DATA_PROFILES: dict[str, dict] = {
    "graphcast": {
        "description": "GraphCast / gc_topmodel (global 0.25 deg, 37 pressure levels, 24h single-level tp + static)",
        "pressure_levels": PRESSURE_LEVELS_37,
        "pressure_vars": PRESSURE_VARS_GRAPHCAST,
        "pressure_hours": HOURS_6H,
        "single_vars": SINGLE_VARS_GRAPHCAST,
        "single_hours": ALL_HOURS,
        "include_static": True,
    },
    "fourcastnet": {
        "description": "FourCastNet / SFNO (global 0.25 deg, 13 pressure levels, u100/v100/tcwv/r, 6-hourly)",
        "pressure_levels": PRESSURE_LEVELS_13,
        "pressure_vars": PRESSURE_VARS_FCN,
        "pressure_hours": HOURS_6H,
        "single_vars": SINGLE_VARS_FCN,
        "single_hours": HOURS_6H,
        "include_static": False,
    },
    "pangu": {
        "description": "Pangu-Weather (global 0.25 deg, 13 pressure levels, 4 surface vars, 6-hourly)",
        "pressure_levels": PRESSURE_LEVELS_13,
        "pressure_vars": PRESSURE_VARS_PANGU,
        "pressure_hours": HOURS_6H,
        "single_vars": SINGLE_VARS_PANGU,
        "single_hours": HOURS_6H,
        "include_static": False,
    },
    "all": {
        "description": "Complete global 3-model superset (GraphCast 37L + FourCastNet + Pangu-Weather + 24h tp)",
        "pressure_levels": PRESSURE_LEVELS_37,
        "pressure_vars": PRESSURE_VARS,
        "pressure_hours": HOURS_6H,
        "single_vars": SINGLE_VARS,
        "single_hours": ALL_HOURS,
        "include_static": True,
    },
}


def is_nonempty(path: Path) -> bool:
    return path.exists() and path.stat().st_size > 0


def warn_if_cds_lag_applies(years: list[int], months: list[str]) -> None:
    """Warn user about Copernicus CDS ERA5 3-5 day processing lag for current month/year."""
    now = dt.datetime.now(dt.timezone.utc)
    if now.year in years and f"{now.month:02d}" in months:
        print(
            "[NOTE] Requested data includes the current month "
            f"({now.year}-{now.month:02d}). CDS ERA5 has a ~3-5 day processing lag; "
            "days near today may not yet be available on CDS."
        )


def parse_years_spec(spec: str) -> list[int]:
    """Parse 'all', '2017-2026', or '2017,2019,2024' into sorted integer years."""
    s = spec.strip().lower()
    if s in ("all", "10yr", "10years"):
        return list(DEFAULT_YEARS)
    years: set[int] = set()
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            start, end = int(a.strip()), int(b.strip())
            if end < start:
                raise ValueError(f"Invalid year range '{part}': end < start.")
            years.update(range(start, end + 1))
        else:
            y = int(part)
            if not (1940 <= y <= 2035):
                raise ValueError(f"Year out of range: {y}")
            years.add(y)
    if not years:
        raise ValueError(f"No valid years parsed from '{spec}'.")
    return sorted(years)


def parse_months_spec(spec: str) -> list[str]:
    """Parse 'all', '01-06', or '01,06,12' into sorted two-digit month strings."""
    s = spec.strip().lower()
    if s in ("all", "01-12", "1-12"):
        return list(ALL_MONTHS)
    months: set[int] = set()
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            start, end = int(a.strip()), int(b.strip())
            if end < start or start < 1 or end > 12:
                raise ValueError(f"Invalid month range '{part}': expected 01-12.")
            months.update(range(start, end + 1))
        else:
            m = int(part)
            if not (1 <= m <= 12):
                raise ValueError(f"Invalid month '{part}': expected 01..12.")
            months.add(m)
    if not months:
        raise ValueError(f"No valid months parsed from '{spec}'.")
    return [f"{m:02d}" for m in sorted(months)]


def prompt_text(
    prompt: str,
    default: str | None = None,
    validator: Callable[[str], str] | None = None,
) -> str:
    """Prompt on terminal with default in [brackets] and retry on invalid input."""
    suffix = f" [default: {default} | press Enter to accept]" if default is not None else ""
    while True:
        raw = input(f"{prompt}{suffix}: ").strip()
        val = raw if raw else (default or "")
        if not val:
            print("  Value is required. Please try again.")
            continue
        if validator is None:
            return val
        try:
            return validator(val)
        except Exception as exc:
            print(f"  Invalid input: {exc}")


def prompt_choice(
    title: str,
    options: list[tuple[str, str]],
    default_key: str,
) -> str:
    """Prompt a numbered menu of (key, description) and return the selected key."""
    print(f"\n{title}")
    default_idx = 1
    for idx, (key, desc) in enumerate(options, start=1):
        marker = " (default)" if key == default_key else ""
        if key == default_key:
            default_idx = idx
        print(f"  {idx}) {key:<12} - {desc}{marker}")

    key_map = {key.lower(): key for key, _ in options}
    while True:
        raw = input(f"Select [1-{len(options)} or exact name] [default: {default_idx} ({default_key}) | Enter]: ").strip()
        if not raw:
            return default_key
        if raw.isdigit():
            i = int(raw)
            if 1 <= i <= len(options):
                return options[i - 1][0]
        elif raw.lower() in key_map:
            return key_map[raw.lower()]
        print(f"  Invalid selection '{raw}'. Enter 1-{len(options)} or option name.")


def prompt_confirm(prompt: str, default: bool = True) -> bool:
    hint = "Y/n" if default else "y/N"
    while True:
        raw = input(f"{prompt} [{hint}]: ").strip().lower()
        if not raw:
            return default
        if raw in ("y", "yes"):
            return True
        if raw in ("n", "no"):
            return False
        print("  Please answer y or n.")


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


def _validate_cds_key(key: str) -> str:
    key = key.strip()
    if len(key) != 36 or ":" in key:
        raise ValueError(f"Invalid CDS API key (length={len(key)}, expected 36-char UUID without ':').")
    return key


def ensure_cds_credentials(cds_key: str | None = None, non_interactive: bool = False) -> None:
    """Resolve CDS API credentials strictly for the current run (CLI flag, env var, or prompt; never cached to disk)."""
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

    if non_interactive or not sys.stdin.isatty():
        raise RuntimeError(
            "Missing CDSAPI_KEY in non-interactive mode. Pass --cds-key <KEY> or set os.environ['CDSAPI_KEY'] for this session."
        )

    print("\n=== Copernicus CDS API Key (Session-Only, Never Cached to Disk) ===")
    print("  1. Sign in (or register) at: https://cds.climate.copernicus.eu/profile")
    print("  2. Visit an ERA5 dataset page -> Download tab -> accept 'Terms of Use' (once per account)")
    print("  3. Copy ONLY your 36-char UUID key (Example: 12345678-1234-5678-9abc-123456789abc — NO 'uid:' prefix)")
    prompt_msg = "Paste 36-char CDS API Key (input hidden): "
    key = (getpass.getpass(prompt_msg) if sys.stdin.isatty() else input(prompt_msg)).strip()
    if not key:
        raise RuntimeError("Missing CDSAPI_KEY.")
    key = _validate_cds_key(key)

    os.environ["CDSAPI_URL"] = url
    os.environ["CDSAPI_KEY"] = key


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
    """Build (cds_dataset_name, request_payload) for global ERA5 single or pressure levels."""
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
    """Build (cds_dataset_name, request_payload) for global static 0.25-deg orography & land-sea mask."""
    return build_era5_request(
        "single",
        2017,
        ["01"],
        days=["01"],
        hours=["00:00"],
        grid=grid,
        variables=STATIC_VARS,
    )


def format_bytes(num_bytes: int) -> str:
    if num_bytes >= 1024 ** 3:
        return f"{num_bytes / (1024 ** 3):.2f} GB"
    return f"{num_bytes / (1024 ** 2):.1f} MB"


def format_eta(seconds: float | None) -> str:
    """Format an ETA duration in seconds into compact `Hh MMm SSs` / `Mm SSs` / `Ss`."""
    if seconds is None or seconds < 0:
        return "--"
    if seconds == float("inf"):
        return "--"
    secs = int(round(seconds))
    if secs >= 3600:
        h, rem = divmod(secs, 3600)
        m, s = divmod(rem, 60)
        return f"{h}h {m:02d}m {s:02d}s"
    if secs >= 60:
        m, s = divmod(secs, 60)
        return f"{m}m {s:02d}s"
    return f"{secs}s"


def download_cds_grib(
    client,
    dataset: str,
    request: dict,
    dest: Path,
    dry_run: bool = False,
    action_label: str = "fetch",
    remote=None,
    progress_interval: float = 5.0,
) -> bool:
    """Download a CDS GRIB atomically to `dest` via `.grib.part` with stage, %, speed, and ETA logs."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if is_nonempty(dest):
        print(f"[stage:downloaded] {dest.name} | already on disk ({dest})", flush=True)
        return False
    if dry_run:
        print(f"[dry-run] {dataset} -> {dest}", flush=True)
        return False
    if remote is None and client is None:
        raise ValueError("cdsapi.Client or pre-submitted Remote is required when dry_run=False.")

    part = dest.with_suffix(dest.suffix + ".part")
    t_start = time.monotonic()
    print(f"[stage:{action_label}] {dest.name} | preparing request...", flush=True)
    active_remote = remote if remote is not None else client.retrieve(dataset, request)

    total_bytes: int | None = None
    if hasattr(type(active_remote), "results_ready") and hasattr(active_remote, "get_results"):
        wait_sleep = 2.0
        last_status: str | None = None
        last_log = 0.0
        while not active_remote.results_ready:
            status = getattr(active_remote, "last_status", None) or "accepted"
            now = time.monotonic()
            if status != last_status or (now - last_log) >= 20.0:
                stage_tag = "running" if status == "running" else "accepted"
                print(
                    f"[stage:{stage_tag}] {dest.name} | CDS status={status} ({now - t_start:.0f}s elapsed)",
                    flush=True,
                )
                last_status = status
                last_log = now
            time.sleep(wait_sleep)
            wait_sleep = min(15.0, wait_sleep * 1.3)

        results = active_remote.get_results()
        try:
            total_bytes = int(results.content_length)
        except Exception:
            total_bytes = None
        size_note = f"{format_bytes(total_bytes)} " if total_bytes else ""
        print(f"[stage:accepted] {dest.name} | {size_note}ready on CDS, starting download...", flush=True)
        download_fn = lambda target: results.download(target)
    else:
        download_fn = lambda target: active_remote.download(target)

    stop_evt = threading.Event()
    dl_start = time.monotonic()

    def _progress_monitor() -> None:
        last_bytes = 0
        last_t = dl_start
        ema_bps: float | None = None
        while not stop_evt.wait(progress_interval):
            if not part.exists():
                continue
            try:
                cur_bytes = part.stat().st_size
            except OSError:
                continue
            now = time.monotonic()
            dt_s = max(1e-6, now - last_t)
            inst_bps = max(0.0, (cur_bytes - last_bytes) / dt_s)
            ema_bps = inst_bps if ema_bps is None else (0.35 * inst_bps + 0.65 * ema_bps)
            eff_bps = ema_bps if ema_bps > 0 else (cur_bytes / max(1e-6, now - dl_start))
            speed_mbs = eff_bps / (1024 * 1024)
            last_bytes = cur_bytes
            last_t = now
            if total_bytes and total_bytes > 0:
                pct = min(100.0, (cur_bytes * 100.0) / total_bytes)
                eta_s = (total_bytes - cur_bytes) / eff_bps if (eff_bps > 0 and cur_bytes < total_bytes) else None
                print(
                    f"[downloading] {dest.name} | {pct:5.1f}% ({format_bytes(cur_bytes)} / {format_bytes(total_bytes)}) "
                    f"| {speed_mbs:.2f} MB/s | ETA {format_eta(eta_s)}",
                    flush=True,
                )
            else:
                print(
                    f"[downloading] {dest.name} | {format_bytes(cur_bytes)} | {speed_mbs:.2f} MB/s | ETA --",
                    flush=True,
                )

    monitor = threading.Thread(target=_progress_monitor, daemon=True)
    monitor.start()
    try:
        max_attempts = 3
        for attempt in range(1, max_attempts + 1):
            try:
                download_fn(str(part))
                break
            except Exception as exc:
                if attempt >= max_attempts:
                    raise
                backoff = min(30, 5 * attempt)
                print(
                    f"[retry] {dest.name} | transient download error ({exc}); retrying in {backoff}s ({attempt}/{max_attempts})...",
                    flush=True,
                )
                time.sleep(backoff)
    finally:
        stop_evt.set()
        monitor.join(timeout=1.0)

    part.replace(dest)
    final_size = dest.stat().st_size
    dl_elapsed = max(1e-6, time.monotonic() - dl_start)
    avg_mbs = final_size / (dl_elapsed * 1024 * 1024)
    print(
        f"[stage:downloaded] {dest.name} | 100.0% ({format_bytes(final_size)}) in {format_eta(dl_elapsed)} "
        f"| avg {avg_mbs:.2f} MB/s -> {dest}",
        flush=True,
    )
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
    cds_key: str | None = None,
    non_interactive: bool = False,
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
            ensure_cds_credentials(cds_key=cds_key, non_interactive=non_interactive)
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
        "pressure",
        year,
        [month],
        days=[day1, day2],
        pressure_levels=PRESSURE_LEVELS_13,
        grid=["1.0", "1.0"],
        variables=DEMO_PRESSURE_VARS,
    )
    download_cds_grib(client, ds_p, req_p, press_path, dry_run=dry_run)

    return single_path, press_path
