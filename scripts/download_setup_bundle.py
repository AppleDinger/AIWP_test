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
    gui_available,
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


PLATFORM_PRESETS = {
    "Linux x86_64 (HPC)": ["manylinux2014_x86_64", "manylinux_2_17_x86_64", "manylinux_2_28_x86_64"],
    "Linux aarch64 (ARM HPC)": ["manylinux2014_aarch64", "manylinux_2_17_aarch64", "manylinux_2_28_aarch64"],
    "Current OS (local)": [],
}

WEATHERNEXT_PURE_DEPS = [
    "chex", "dask", "dinosaur-dycore", "dm-tree", "fiddle", "h5netcdf",
    "jraph", "pandas", "pyproj", "rtree", "scipy", "trimesh",
    "typing_extensions", "xarray_tensorstore",
]


def download_wheelhouse(
    wheel_dir: Path,
    jax_target: str = "jax[cuda12]",
    target_os: str = "Linux x86_64 (HPC)",
    python_version: str = "3.11",
    force: bool = False,
    dry_run: bool = False,
) -> None:
    wheel_dir.mkdir(parents=True, exist_ok=True)
    sig = f"{target_os}|{python_version}|{jax_target}"
    marker = wheel_dir / ".wheels_complete"
    if marker.exists() and marker.read_text(encoding="utf-8").strip() == sig and not force:
        print(f"[skip] Wheelhouse already built for {sig} ({wheel_dir})")
        return

    platforms = PLATFORM_PRESETS.get(target_os, [])
    if platforms:
        plat_flags: list[str] = []
        for p in platforms:
            plat_flags.extend(["--platform", p])
        cmds = [
            [
                sys.executable, "-m", "pip", "download",
                "--dest", str(wheel_dir),
                *plat_flags,
                "--python-version", python_version,
                "--only-binary=:all:",
                "-r", str(ROOT_DIR / "requirements.txt"),
            ],
            [
                sys.executable, "-m", "pip", "download",
                "--dest", str(wheel_dir),
                *plat_flags,
                "--python-version", python_version,
                "--only-binary=:all:",
                "gcsfs", "dm-haiku", jax_target, *WEATHERNEXT_PURE_DEPS,
            ],
            [
                sys.executable, "-m", "pip", "wheel",
                "--no-deps", "--wheel-dir", str(wheel_dir),
                "git+https://github.com/google-deepmind/xarray_jax.git@v0.1.1",
                "git+https://github.com/google-deepmind/graphcast.git",
            ],
        ]
    else:
        cmds = [
            [sys.executable, "-m", "pip", "wheel", "--wheel-dir", str(wheel_dir), "-r", str(ROOT_DIR / "requirements.txt")],
            [
                sys.executable, "-m", "pip", "wheel", "--wheel-dir", str(wheel_dir),
                "gcsfs", "dm-haiku", jax_target,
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
        marker.write_text(f"{sig}\n", encoding="utf-8")


def _select_setup_gui(
    available: list[tuple[str, int | None]],
    default_jax: str,
    default_os: str,
    default_py: str,
) -> tuple[list[str], str, str, str]:
    import tkinter as tk
    from tkinter import messagebox, ttk

    root = tk.Tk()
    root.title("GraphCast Setup Bundle Downloader")
    root.resizable(False, False)
    frm = ttk.Frame(root, padding=16)
    frm.grid(sticky="nsew")

    ttk.Label(frm, text="Select GraphCast Model(s) to Download:", font=("Segoe UI", 10, "bold")).grid(
        row=0, column=0, columnspan=2, sticky="w", pady=(0, 6)
    )

    all_var = tk.BooleanVar(value=True)
    item_vars: list[tk.BooleanVar] = []

    def _toggle_all() -> None:
        state = all_var.get()
        for v in item_vars:
            v.set(state)

    def _sync_all() -> None:
        all_var.set(all(v.get() for v in item_vars))

    ttk.Checkbutton(frm, text="0) ALL available models", variable=all_var, command=_toggle_all).grid(
        row=1, column=0, columnspan=2, sticky="w", pady=2
    )
    for idx, (subpath, size_bytes) in enumerate(available, start=1):
        name = Path(subpath).name
        size_str = f" ({size_bytes / (1024 ** 2):.1f} MB)" if size_bytes else ""
        v = tk.BooleanVar(value=True)
        item_vars.append(v)
        ttk.Checkbutton(frm, text=f"{idx}) {name}{size_str}", variable=v, command=_sync_all).grid(
            row=idx + 1, column=0, columnspan=2, sticky="w", padx=(16, 0), pady=2
        )

    r0 = len(available) + 2
    ttk.Label(frm, text="Target HPC OS / Architecture:", font=("Segoe UI", 9, "bold")).grid(
        row=r0, column=0, sticky="w", pady=(12, 4)
    )
    os_var = tk.StringVar(value=default_os)
    ttk.Combobox(frm, textvariable=os_var, values=list(PLATFORM_PRESETS.keys()), state="readonly", width=26).grid(
        row=r0, column=1, sticky="w", padx=(10, 0), pady=(12, 4)
    )

    ttk.Label(frm, text="Target HPC Python Version:", font=("Segoe UI", 9, "bold")).grid(
        row=r0 + 1, column=0, sticky="w", pady=4
    )
    py_var = tk.StringVar(value=default_py)
    ttk.Combobox(frm, textvariable=py_var, values=["3.10", "3.11", "3.12", "3.13"], state="readonly", width=26).grid(
        row=r0 + 1, column=1, sticky="w", padx=(10, 0), pady=4
    )

    ttk.Label(frm, text="Target HPC JAX / CUDA:", font=("Segoe UI", 9, "bold")).grid(
        row=r0 + 2, column=0, sticky="w", pady=4
    )
    jax_var = tk.StringVar(value=default_jax)
    ttk.Combobox(frm, textvariable=jax_var, values=["jax[cuda12]", "jax[cpu]"], state="readonly", width=26).grid(
        row=r0 + 2, column=1, sticky="w", padx=(10, 0), pady=4
    )

    result: dict = {"ok": False}

    def _start() -> None:
        if all_var.get():
            chosen = [s for s, _ in available]
        else:
            chosen = [s for (s, _), v in zip(available, item_vars) if v.get()]
        if not chosen:
            messagebox.showwarning("No Model Selected", "Please select at least one model (or ALL).", parent=root)
            return
        result["ok"] = True
        result["models"] = chosen
        result["jax"] = jax_var.get()
        result["os"] = os_var.get()
        result["py"] = py_var.get()
        root.destroy()

    def _cancel() -> None:
        root.destroy()

    btns = ttk.Frame(frm)
    btns.grid(row=r0 + 3, column=0, columnspan=2, sticky="e", pady=(14, 0))
    ttk.Button(btns, text="Cancel", command=_cancel).grid(row=0, column=0, padx=(0, 8))
    ttk.Button(btns, text="Start Download", command=_start).grid(row=0, column=1)

    root.mainloop()
    if not result["ok"]:
        raise SystemExit("Setup cancelled by user.")
    return result["models"], result["jax"], result["os"], result["py"]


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
    parser.add_argument("--target-os", choices=list(PLATFORM_PRESETS.keys()), default="Linux x86_64 (HPC)")
    parser.add_argument("--python-version", default="3.11", help="Target HPC Python version (e.g. 3.10, 3.11, 3.12, 3.13)")
    parser.add_argument("--models", type=str, default=None, help="0 for all, or comma-separated indices (e.g. 1,2)")
    parser.add_argument("--force-wheels", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    jax_target = args.jax_target
    target_os = args.target_os
    py_ver = args.python_version
    if args.models is None and gui_available():
        available = list_available_models()
        selected_models, jax_target, target_os, py_ver = _select_setup_gui(available, jax_target, target_os, py_ver)
    else:
        selected_models = None

    print("=== 1/4 Building offline Python wheelhouse ===")
    download_wheelhouse(
        args.wheel_dir,
        jax_target=jax_target,
        target_os=target_os,
        python_version=py_ver,
        force=args.force_wheels,
        dry_run=args.dry_run,
    )

    print("\n=== 2/4 Downloading GraphCast model(s) & normalization stats (GCS) ===")
    if selected_models is None:
        selected_models = select_models(args.models)
    for subpath in selected_models + GCS_STATS_AND_SAMPLE:
        download_url(gcs_url(subpath), args.cache_dir / Path(subpath).name, dry_run=args.dry_run)

    print("\n=== 3/4 Downloading 2-day 1.0-deg ERA5 demo dataset (CDS) ===")
    demo_files = download_demo_2day(args.cache_dir, dry_run=args.dry_run)

    if args.dry_run:
        print("\n[DRY-RUN] Setup bundle plan complete.")
        return 0

    print("\n=== 4/4 Verifying setup downloads ===")
    ok = verify_setup(args.wheel_dir, args.cache_dir, selected_models, demo_files)
    if gui_available():
        import tkinter as tk
        from tkinter import messagebox
        r = tk.Tk(); r.withdraw()
        if ok:
            messagebox.showinfo("Setup Complete", "ALL SETUP DOWNLOADS COMPLETE!\nReady to transfer to HPC.", parent=r)
        else:
            messagebox.showerror("Setup Incomplete", "Some setup files are missing. Check terminal output.", parent=r)
        r.destroy()
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
