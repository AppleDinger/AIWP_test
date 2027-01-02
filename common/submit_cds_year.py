"""Concurrent headless CDS ERA5 downloader with two-phase batch submit and transfer-aware tracking.

Phase 1 submits ALL pending CDS requests up front (non-blocking `wait_until_complete=False`)
and persists `request_id`s in `era5_pending_jobs.json`, so CDS processes all jobs server-side
in parallel. Phase 2 runs concurrent download workers as jobs complete.

Also checks `era5_tracking.json` for files marked downloaded/transferred that are missing
from `datasets/`, and prompts the user to confirm whether to skip them or re-download (in case
datasets were lost).

Requires ONLY Python >= 3.8 + `cdsapi` (`pip install -r requirements-datasets.txt`).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import socket
import sys
import threading
import time
from pathlib import Path
from typing import Callable

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from common.download_common import (
    ALL_MONTHS,
    DATA_PROFILES,
    DEFAULT_YEARS,
    build_era5_request,
    build_static_era5_request,
    download_cds_grib,
    ensure_cds_credentials,
    ensure_cdsapi,
    is_nonempty,
    parse_months_spec,
    parse_years_spec,
    prompt_choice,
    prompt_confirm,
    prompt_text,
    warn_if_cds_lag_applies,
)
from common.env_checks import is_colab
from common.gui_prompts import FormField, GuiUnavailableError, LinkButton, can_use_gui, prompt_gui_form
from common.track_era5 import (
    get_tracking_status,
    mark_downloaded,
    sync_from_datasets,
)

REQUESTED_LOG = ROOT_DIR / "era5_requested_years.json"
PENDING_JOBS_FILE = ROOT_DIR / "era5_pending_jobs.json"
_PENDING_LOCK = threading.Lock()


def _load_requested_years() -> list[int]:
    if not REQUESTED_LOG.exists():
        return []
    try:
        return sorted({int(y) for y in json.loads(REQUESTED_LOG.read_text(encoding="utf-8"))})
    except Exception:
        return []


def _record_requested_years(years: list[int]) -> None:
    REQUESTED_LOG.parent.mkdir(parents=True, exist_ok=True)
    merged = sorted(set(_load_requested_years()) | set(years))
    REQUESTED_LOG.write_text(json.dumps(merged), encoding="utf-8")


def _load_pending_jobs(path: Path = PENDING_JOBS_FILE) -> dict[str, dict]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_pending_jobs(data: dict[str, dict], path: Path = PENDING_JOBS_FILE) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def _record_pending_job(dest: Path, dataset: str, request_id: str, path: Path = PENDING_JOBS_FILE) -> None:
    with _PENDING_LOCK:
        jobs = _load_pending_jobs(path)
        jobs[str(dest.resolve())] = {"dataset": dataset, "request_id": request_id}
        _save_pending_jobs(jobs, path)


def _clear_pending_job(dest: Path, path: Path = PENDING_JOBS_FILE) -> None:
    with _PENDING_LOCK:
        jobs = _load_pending_jobs(path)
        key = str(dest.resolve())
        if key in jobs:
            del jobs[key]
            _save_pending_jobs(jobs, path)


def _year_summary_lines(datasets_dir: Path) -> str:
    lines: list[str] = []
    req_years = _load_requested_years()
    for y in DEFAULT_YEARS:
        full_single = is_nonempty(datasets_dir / "single_levels" / f"era5_single_{y}.grib")
        s_cnt = 12 if full_single else sum(
            is_nonempty(datasets_dir / "single_levels" / str(y) / f"era5_single_{y}_{m}.grib") for m in ALL_MONTHS
        )
        p_cnt = sum(
            is_nonempty(datasets_dir / "pressure_levels" / str(y) / f"era5_pressure_{y}_{m}.grib") for m in ALL_MONTHS
        )
        s_xfer = sum(1 for m in ALL_MONTHS if get_tracking_status(y, m, "single")[1])
        p_xfer = sum(1 for m in ALL_MONTHS if get_tracking_status(y, m, "pressure")[1])
        if s_cnt or p_cnt or s_xfer or p_xfer or y in req_years:
            tag = " (requested)" if y in req_years else ""
            xfer_note = f" | tracked_xfer: S={s_xfer}/12, P={p_xfer}/12" if (s_xfer or p_xfer) else ""
            lines.append(f"  {y}: on_disk S={s_cnt}/12, P={p_cnt}/12{xfer_note}{tag}")
    return "\n".join(lines) if lines else "  No years requested, tracked, or downloaded in this directory yet."


TaskItem = tuple[str, dict, Path, tuple[int, str, str]]


def collect_tasks_with_tracking(
    datasets_dir: Path,
    years: list[int],
    months: list[str],
    profile: str,
    ignore_tracking: bool = False,
    force: bool = False,
    non_interactive: bool = False,
    yes: bool = False,
) -> list[TaskItem]:
    """Build download tasks, confirming with user before skipping missing files marked downloaded/transferred."""
    cfg = DATA_PROFILES[profile]
    if not ignore_tracking and datasets_dir.exists():
        sync_from_datasets(datasets_dir)

    needed_tasks: list[TaskItem] = []
    tracked_missing: list[tuple[TaskItem, bool, bool]] = []

    if cfg["include_static"]:
        static_path = datasets_dir / "era5_static_025.grib"
        if force or not is_nonempty(static_path):
            ds_st, req_st = build_static_era5_request()
            item: TaskItem = (ds_st, req_st, static_path, (2017, "static", "01"))
            dl, xfer = get_tracking_status(2017, "01", "static")
            if (not ignore_tracking) and (not force) and (dl or xfer):
                tracked_missing.append((item, dl, xfer))
            else:
                needed_tasks.append(item)

    for year in years:
        y_str = str(year)
        full_single = (not force) and is_nonempty(datasets_dir / "single_levels" / f"era5_single_{year}.grib")
        for m in months:
            if not full_single:
                sp = datasets_dir / "single_levels" / y_str / f"era5_single_{year}_{m}.grib"
                if force or not is_nonempty(sp):
                    ds_s, req_s = build_era5_request(
                        "single",
                        year,
                        [m],
                        hours=cfg["single_hours"],
                        variables=cfg["single_vars"],
                    )
                    item_s: TaskItem = (ds_s, req_s, sp, (year, "single", m))
                    dl, xfer = get_tracking_status(year, m, "single")
                    if (not ignore_tracking) and (not force) and (dl or xfer):
                        tracked_missing.append((item_s, dl, xfer))
                    else:
                        needed_tasks.append(item_s)

            pp = datasets_dir / "pressure_levels" / y_str / f"era5_pressure_{year}_{m}.grib"
            if force or not is_nonempty(pp):
                ds_p, req_p = build_era5_request(
                    "pressure",
                    year,
                    [m],
                    hours=cfg["pressure_hours"],
                    pressure_levels=cfg["pressure_levels"],
                    variables=cfg["pressure_vars"],
                )
                item_p: TaskItem = (ds_p, req_p, pp, (year, "pressure", m))
                dl, xfer = get_tracking_status(year, m, "pressure")
                if (not ignore_tracking) and (not force) and (dl or xfer):
                    tracked_missing.append((item_p, dl, xfer))
                else:
                    needed_tasks.append(item_p)

    if tracked_missing:
        n_xfer = sum(1 for _, _, xfer in tracked_missing if xfer)
        n_dl_only = len(tracked_missing) - n_xfer
        print(
            f"\n[tracking] {len(tracked_missing)} file(s) not on disk in {datasets_dir} "
            f"are already recorded in era5_tracking.json "
            f"({n_xfer} transferred, {n_dl_only} downloaded-only):"
        )
        for (_, _, _, (yr, kind, m)), dl, xfer in tracked_missing[:10]:
            state = "transferred" if xfer else "downloaded"
            label = "era5_static_025" if kind == "static" else f"{yr}-{m} {kind}"
            print(f"  - {label} [{state}]")
        if len(tracked_missing) > 10:
            print(f"  ... and {len(tracked_missing) - 10} more.")

        if non_interactive or yes or not sys.stdin.isatty():
            print(
                "[tracking] Auto-skipping tracked/transferred files. "
                "(Pass --ignore-tracking if those datasets were lost and need re-downloading.)"
            )
        else:
            skip_tracked = prompt_confirm(
                "Skip these tracked files (confirm they are safely transferred/backed up)? "
                "Answer 'n' if datasets were lost and must be re-downloaded",
                default=True,
            )
            if not skip_tracked:
                print("[tracking] Re-queuing tracked missing files for download from CDS.")
                needed_tasks.extend(item for item, _, _ in tracked_missing)

    return needed_tasks


def _submit_all_upfront(
    tasks: list[TaskItem],
    pending_path: Path | None = None,
    pace_seconds: float = 0.15,
) -> list[tuple[TaskItem, object | None]]:
    """Phase 1: Submit all pending requests to CDS without blocking; re-attach existing request_ids."""
    import cdsapi

    p_file = pending_path or PENDING_JOBS_FILE
    submit_client = cdsapi.Client(wait_until_complete=False, quiet=True)
    pending_jobs = _load_pending_jobs(p_file)
    submitted: list[tuple[TaskItem, object | None]] = []
    batch_halted = False

    print(f"\n=== Phase 1: Submitting {len(tasks)} CDS request(s) up front (non-blocking) ===")
    for idx, task in enumerate(tasks):
        ds, req, dest, (yr, kind, m) = task
        if batch_halted:
            submitted.append((task, None))
            continue

        dest_key = str(dest.resolve())
        existing = pending_jobs.get(dest_key)
        remote = None

        if existing and existing.get("request_id") and hasattr(submit_client, "client") and hasattr(submit_client.client, "get_remote"):
            req_id = existing["request_id"]
            try:
                cand = submit_client.client.get_remote(req_id)
                st = cand.status
                if st not in ("failed", "rejected", "deleted", "dismissed"):
                    remote = cand
                    print(f"[stage:submitted] {dest.name} ({idx + 1}/{len(tasks)}) -> reattached job {req_id} (status={st})", flush=True)
            except Exception:
                remote = None

        if remote is None:
            try:
                if idx > 0 and pace_seconds > 0:
                    time.sleep(pace_seconds)
                remote = submit_client.retrieve(ds, req)
                req_id = getattr(remote, "request_id", None)
                if req_id:
                    _record_pending_job(dest, ds, str(req_id), path=p_file)
                    print(f"[stage:submitted] {dest.name} ({idx + 1}/{len(tasks)}) -> job {req_id}", flush=True)
                else:
                    print(f"[stage:submitted] {dest.name} ({idx + 1}/{len(tasks)})", flush=True)
            except Exception as exc:
                print(
                    f"[WARN] Batch submission paused at {idx + 1}/{len(tasks)} ({exc}). "
                    "Remaining requests will be submitted inside Phase 2 workers as slots free up."
                )
                batch_halted = True
                remote = None

        submitted.append((task, remote))

    return submitted


def _download_submitted_task(
    task: TaskItem,
    remote: object | None,
    force: bool = False,
    pending_path: Path | None = None,
    on_file_downloaded: Callable[[Path, tuple[int, str, str]], None] | None = None,
) -> Path:
    import cdsapi

    p_file = pending_path or PENDING_JOBS_FILE
    ds, req, dest, (yr, kind, m) = task
    if force and dest.exists():
        dest.unlink()

    client = None if remote is not None else cdsapi.Client()
    if download_cds_grib(client, ds, req, dest, action_label="download", remote=remote):
        mark_downloaded(yr, m, kind)
        _clear_pending_job(dest, path=p_file)
        if on_file_downloaded is not None:
            on_file_downloaded(dest, (yr, kind, m))
    return dest


def submit_downloads(
    years: list[int],
    months: list[str],
    profile: str = "all",
    max_workers: int = 6,
    dry_run: bool = False,
    datasets_dir: Path | None = None,
    ignore_tracking: bool = False,
    force: bool = False,
    cds_key: str | None = None,
    non_interactive: bool = False,
    yes: bool = False,
    on_file_downloaded: Callable[[Path, tuple[int, str, str]], None] | None = None,
) -> bool:
    ds_dir = datasets_dir or (ROOT_DIR / "datasets")
    cfg = DATA_PROFILES[profile]
    tasks = collect_tasks_with_tracking(
        ds_dir,
        years=years,
        months=months,
        profile=profile,
        ignore_tracking=ignore_tracking,
        force=force,
        non_interactive=non_interactive,
        yes=yes,
    )

    if not tasks:
        print(f"[skip] All requested global ERA5 files for years={years[0]}..{years[-1]} months={months} are complete or confirmed transferred.")
        return True

    warn_if_cds_lag_applies(years, months)

    if is_colab() and (len(years) > 1 or len(months) > 3):
        print(
            f"[COLAB DISK NOTE] Downloading {len(years)} year(s) x {len(months)} month(s) of global 0.25-deg ERA5 "
            "requires substantial disk space (tens to hundreds of GB). Ensure `--datasets-dir` points to storage "
            "with sufficient quota (e.g. Colab Pro disk or large Google Drive), or target specific months (`--years 2024 --months 01`)."
        )

    year_label = f"{years[0]}" if len(years) == 1 else f"{years[0]}-{years[-1]} ({len(years)}y)"
    print(
        f"\n=== Global CDS Plan: {len(tasks)} request(s) | profile={profile} | years={year_label} | "
        f"months={len(months)} | levels={len(cfg['pressure_levels'])} | single_hours={len(cfg['single_hours'])}/day | "
        f"workers={min(max_workers, len(tasks))} ==="
    )
    if dry_run:
        for ds, _, dest, _ in tasks:
            print(f"[dry-run] {ds} -> {dest}")
        return True

    ensure_cdsapi()
    ensure_cds_credentials(cds_key=cds_key, non_interactive=non_interactive)
    has_proxy = any(os.environ.get(v) for v in ("https_proxy", "HTTPS_PROXY", "http_proxy", "HTTP_PROXY"))
    if not has_proxy:
        try:
            socket.getaddrinfo("cds.climate.copernicus.eu", 443)
        except OSError as exc:
            print(
                f"[FAIL] Cannot resolve cds.climate.copernicus.eu ({exc}). "
                "Verify internet access or set HTTPS_PROXY/https_proxy if behind a proxy."
            )
            return False

    _record_requested_years(years)

    # Phase 1: Submit all relevant CDS requests up front so CDS processes them in parallel
    submitted_pairs = _submit_all_upfront(tasks)

    # Phase 2: Download workers poll & stream finished results concurrently
    print(f"\n=== Phase 2: Running {min(max_workers, len(submitted_pairs))} download worker(s) ===")
    errors: list[tuple[Path, Exception]] = []
    with ThreadPoolExecutor(max_workers=min(max_workers, len(submitted_pairs))) as pool:
        futs = {
            pool.submit(_download_submitted_task, task, remote, force, PENDING_JOBS_FILE, on_file_downloaded): task[2]
            for task, remote in submitted_pairs
        }
        for fut in as_completed(futs):
            dest = futs[fut]
            try:
                fut.result()
            except Exception as exc:
                print(f"[ERROR] {dest.name}: {exc}")
                errors.append((dest, exc))

    if errors:
        print(f"\n[FAIL] {len(errors)} request(s) failed. Re-run the same command to resume remaining/pending jobs.")
        return False
    print(f"\n[PASS] ALL GLOBAL ERA5 DOWNLOADS COMPLETE ({year_label}, {len(months)} months/year, profile={profile})!")
    print("       Tip: If you later offload or archive datasets/ to Drive/backup, mark them with:")
    print("       python common/track_era5.py --mark-all-transferred")
    return True


def resolve_download_plan(
    datasets_dir: Path,
    years_arg: str | None = None,
    year_arg: int | None = None,
    months_arg: str | None = None,
    profile_arg: str | None = None,
    workers: int = 6,
    non_interactive: bool = False,
    yes: bool = False,
    confirm_label: str = "Proceed with CDS download plan?",
) -> tuple[list[int], list[str], str] | None:
    """Resolve (years, months, profile) from CLI flags or interactive prompts."""
    if years_arg is not None:
        years = parse_years_spec(years_arg)
    elif year_arg is not None:
        years = [year_arg]
    elif non_interactive:
        years = list(DEFAULT_YEARS)
    else:
        print("\nCurrent global ERA5 status (disk + era5_tracking.json):")
        print(_year_summary_lines(datasets_dir))
        raw_years = prompt_text(
            "\nWhich YEARS to download? Enter single year ('2017'), range ('2017-2020'), list ('2017,2024'), or 'all' (2017-2026)",
            default="2017",
            validator=lambda s: (parse_years_spec(s), s)[1],
        )
        years = parse_years_spec(raw_years)

    if months_arg is not None:
        months = parse_months_spec(months_arg)
    elif non_interactive:
        months = list(ALL_MONTHS)
    else:
        raw_months = prompt_text(
            "Which MONTHS to download? Enter '12' (Dec), range ('01-03'), list ('01,07'), or 'all' (01-12)",
            default="12",
            validator=lambda s: (parse_months_spec(s), s)[1],
        )
        months = parse_months_spec(raw_months)

    profile = profile_arg
    if profile is None:
        if non_interactive:
            profile = "all"
        else:
            profile = prompt_choice(
                "Select global ERA5 variable/level profile:",
                [(k, v["description"]) for k, v in DATA_PROFILES.items()],
                default_key="all",
            )

    if not non_interactive and not yes:
        print(
            f"\n[plan] global ERA5 | profile={profile} | years={years[0]}..{years[-1]} ({len(years)}y) | "
            f"months={months} | datasets_dir={datasets_dir} | workers={workers}"
        )
        if not prompt_confirm(confirm_label, default=True):
            print("Cancelled.")
            return None

    return years, months, profile


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Independent first-step global CDS ERA5 downloader (two-phase submit + download, transfer-aware tracking)."
    )
    parser.add_argument("--years", type=str, default=None, help="all (2017-2026), range (2017-2020), or list (2017,2024)")
    parser.add_argument("--year", type=int, default=None, help="Single target year shortcut (e.g. 2017)")
    parser.add_argument("--months", type=str, default=None, help="all (01-12), range (01-06), or list (01,07)")
    parser.add_argument(
        "--profile",
        choices=list(DATA_PROFILES.keys()),
        default=None,
        help="Global ERA5 data profile (default: all)",
    )
    parser.add_argument("--datasets-dir", type=Path, default=ROOT_DIR / "datasets", help="Destination datasets directory")
    parser.add_argument("--cds-key", type=str, default=None, help="36-char CDS API key (prompts in terminal if omitted)")
    parser.add_argument("--ignore-tracking", action="store_true", help="Ignore era5_tracking.json and re-download missing disk files")
    parser.add_argument("--force", action="store_true", help="Overwrite existing GRIB files")
    parser.add_argument("--workers", type=int, default=6, help="Concurrent download workers (default: 6)")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("-y", "--yes", action="store_true", help="Skip confirmation prompts while allowing token/key prompts")
    parser.add_argument("--gui", action="store_true", help="Open desktop Tkinter GUI selector (with dropdowns)")
    parser.add_argument("--no-gui", action="store_true", help="Force terminal text prompts instead of GUI")
    parser.add_argument("--non-interactive", action="store_true", help="Never prompt; use defaults or fail on missing key")
    args = parser.parse_args()

    missing_core = args.years is None and args.year is None and args.months is None and args.profile is None
    if not args.non_interactive and not args.yes and can_use_gui(force_gui=args.gui, no_gui=args.no_gui) and (args.gui or missing_core):
        try:
            picked = prompt_gui_form(
                title="AIWP_test — Download Global ERA5 Datasets (Copernicus CDS)",
                instructions=(
                    "Select which ERA5 years, months, and model profile to download, choose a local destination folder, "
                    "and paste your 36-character Copernicus CDS API Key (not saved to disk)."
                ),
                links=[LinkButton("Open CDS Profile (Get API Key)", "https://cds.climate.copernicus.eu/profile")],
                fields=[
                    FormField("years", "Years", "combo", default=args.years or (str(args.year) if args.year else "2017"),
                              options=["2017", "2018", "2019", "2020", "2021", "2022", "2023", "2024", "2025", "2026", "all"],
                              help_text="Example: '2017', '2017-2020', or 'all' (Default: 2017)"),
                    FormField("months", "Months", "combo", default=args.months or "12",
                              options=["12", "01", "02", "03", "04", "05", "06", "07", "08", "09", "10", "11", "01-03", "all"],
                              help_text="Example: '12' (Dec), '01-03', or 'all' (Default: 12)"),
                    FormField("profile", "Data Profile", "combo", default=args.profile or "all",
                              options=list(DATA_PROFILES.keys()), readonly_combo=True,
                              help_text="'all' downloads superset for GraphCast + FourCastNet + Pangu (Default: all)"),
                    FormField("datasets_dir", "Datasets Folder", "dir", default=str(args.datasets_dir),
                              help_text="Local directory to save GRIBs (Default: ./datasets)"),
                    FormField("cds_key", "CDS API Key (36-char UUID)", "secret", default=args.cds_key or os.environ.get("CDSAPI_KEY", ""),
                              help_text="Paste 36-char UUID without 'uid:' (Example: 12345678-1234-5678-9abc-123456789abc)"),
                ],
                submit_label="Start Download",
            )
            if picked is None:
                print("Cancelled.")
                return 0
            args.years = picked["years"] or "2017"
            args.months = picked["months"] or "12"
            args.profile = picked["profile"] or "all"
            if picked["datasets_dir"]:
                args.datasets_dir = Path(picked["datasets_dir"])
            if picked["cds_key"]:
                args.cds_key = picked["cds_key"]
            args.yes = True
        except GuiUnavailableError:
            pass

    datasets_dir = args.datasets_dir
    plan = resolve_download_plan(
        datasets_dir=datasets_dir,
        years_arg=args.years,
        year_arg=args.year,
        months_arg=args.months,
        profile_arg=args.profile,
        workers=args.workers,
        non_interactive=args.non_interactive,
        yes=args.yes,
    )
    if plan is None:
        return 0
    years, months, profile = plan

    ok = submit_downloads(
        years=years,
        months=months,
        profile=profile,
        max_workers=args.workers,
        dry_run=args.dry_run,
        datasets_dir=datasets_dir,
        ignore_tracking=args.ignore_tracking,
        force=args.force,
        cds_key=args.cds_key,
        non_interactive=args.non_interactive,
        yes=args.yes,
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
