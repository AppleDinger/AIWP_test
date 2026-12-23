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


def ensure_cds_credentials() -> None:
    cdsapirc_path = Path.home() / ".cdsapirc"
    url = os.environ.get("CDSAPI_URL", "").strip() or "https://cds.climate.copernicus.eu/api"

    if os.environ.get("CDSAPI_KEY", "").strip():
        return
    if is_nonempty(cdsapirc_path):
        return

    key = _read_dotenv_key(ROOT_DIR / ".env")
    if not key and gui_available():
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


def gcs_url(subpath: str) -> str:
    return f"{GCS_BASE_URL}/{urllib.parse.quote(subpath)}"
