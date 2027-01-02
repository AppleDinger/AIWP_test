"""Download ERA5 datasets (via submit_cds_year) and stream each file to Google Drive as soon as it finishes.

Authentication (Single Method — Least Effort, Multi-Account Safe):
  Paste a Google OAuth 2.0 Access Token (`ya29...`) obtained in ~20 seconds from
  https://developers.google.com/oauthplayground/ (Drive API v3 -> https://www.googleapis.com/auth/drive).
  No Google Cloud project, no client_secrets.json, and no cached tokens on disk.
  If a token expires (~60 min) during a large upload, the script pauses safely and
  prompts for a fresh token to resume from the exact byte offset.
"""

from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
import getpass
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Optional

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from common.download_common import (
    DATA_PROFILES,
    ensure_cds_credentials,
    ensure_cdsapi,
    format_bytes,
    format_eta,
    is_nonempty,
    prompt_confirm,
    prompt_text,
    resolve_single_grib,
)
from common.gui_prompts import FormField, GuiUnavailableError, LinkButton, can_use_gui, prompt_gui_form
from common.submit_cds_year import resolve_download_plan, submit_downloads
from common.track_era5 import get_tracking_status, mark_transferred

DRIVE_ABOUT_URL = "https://www.googleapis.com/drive/v3/about"
DRIVE_FILES_URL = "https://www.googleapis.com/drive/v3/files"
DRIVE_UPLOAD_URL = "https://www.googleapis.com/upload/drive/v3/files"
DEFAULT_CHUNK_BYTES = 16 * 1024 * 1024  # 16 MB (must be a multiple of 256 KB)
TRANSIENT_STATUS_CODES = {429, 500, 502, 503, 504}


def ensure_requests() -> None:
    """Ensure `requests` is importable for Google Drive API calls."""
    try:
        import requests  # noqa: F401
    except ImportError:
        print("[setup] Installing requests for Google Drive uploads...")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "requests>=2.31.0"], check=True)


def normalize_drive_token(raw: str) -> str:
    """Clean and validate a pasted Google OAuth 2.0 Bearer access token."""
    tok = raw.strip()
    if tok.lower().startswith("bearer "):
        tok = tok[7:].strip()
    if not tok:
        raise ValueError("Google Drive access token cannot be empty.")
    if tok.startswith("AIza"):
        raise ValueError(
            "Received a read-only Google API key (`AIza...`), which cannot upload to Google Drive. "
            "Paste an OAuth 2.0 Access Token (`ya29...`) from https://developers.google.com/oauthplayground/."
        )
    return tok


def _print_oauth_playground_help() -> None:
    print("\n=== How to Get Your Google Drive Access Token (ya29..., ~20 seconds, Zero Caching) ===")
    print("  1. Open in your browser : https://developers.google.com/oauthplayground/")
    print("  2. Left panel (Step 1)  : Expand 'Drive API v3' -> check 'https://www.googleapis.com/auth/drive'")
    print("                            -> click the blue 'Authorize APIs' button")
    print("  3. Google Sign-In       : Sign into whichever Google Drive account holds your destination Drive -> Allow")
    print("  4. Left panel (Step 2)  : Click blue 'Exchange authorization code for tokens' button")
    print("  5. Copy 'Access token'  : Starts with 'ya29.' (Example: ya29.a0AfH6SM... — do NOT copy 'AIza...')")
    print("  Tip: Keep that browser tab open! If a run takes >1 hour, click 'Refresh access token' in Step 2 to get a new ya29 token.")


def prompt_drive_token(
    reason: str = "Paste Google Drive OAuth Access Token starting with 'ya29.' (Example: ya29.a0AfH6SM...)",
) -> str:
    """Prompt for a Google Drive OAuth 2.0 access token via terminal or Jupyter/Colab stdin."""
    if sys.stdin.isatty():
        raw = getpass.getpass(f"{reason}: ")
    else:
        raw = input(f"{reason}: ")
    return normalize_drive_token(raw)


def _escape_drive_q(value: str) -> str:
    return value.replace("\\", "\\\\").replace("'", "\\'")


def _parse_range_end(range_header: str) -> Optional[int]:
    """Parse Drive `Range: bytes=0-<end>` header and return next byte offset (`end + 1`)."""
    m = re.search(r"bytes=\d+-(\d+)", range_header or "")
    return int(m.group(1)) + 1 if m else None


class GoogleDriveUploader:
    """Resumable chunked Google Drive API v3 uploader using an OAuth 2.0 Bearer access token."""

    def __init__(
        self,
        token: str,
        drive_folder: str = "AIWP_data/datasets",
        root_folder_id: str | None = None,
        chunk_bytes: int = DEFAULT_CHUNK_BYTES,
        token_refresh_fn: Callable[[], str] | None = None,
        session: Any | None = None,
    ) -> None:
        if chunk_bytes <= 0 or chunk_bytes % (256 * 1024) != 0:
            raise ValueError("chunk_bytes must be a positive multiple of 256 KB (262144 bytes).")
        self._token = normalize_drive_token(token)
        self.drive_folder = drive_folder.strip().strip("/")
        self.root_folder_id = root_folder_id
        self.chunk_bytes = chunk_bytes
        self._token_refresh_fn = token_refresh_fn
        if session is None:
            ensure_requests()
            import requests
            self.session = requests.Session()
        else:
            self.session = session
        self._auth_lock = threading.Lock()
        self._folder_lock = threading.Lock()
        self._folder_cache: dict[tuple[str, str], str] = {}
        self._target_root_id: Optional[str] = None

    def _current_token_and_header(self) -> tuple[str, dict[str, str]]:
        with self._auth_lock:
            tok = self._token
        return tok, {"Authorization": f"Bearer {tok}"}

    def _handle_401(self, failed_token: str) -> bool:
        """Prompt once under lock for a fresh token if `failed_token` is still active."""
        with self._auth_lock:
            if self._token != failed_token:
                return True
            if self._token_refresh_fn is None:
                return False
            self._token = normalize_drive_token(self._token_refresh_fn())
            return True

    def _request(self, method: str, url: str, max_retries: int = 5, **kwargs: Any) -> Any:
        headers = dict(kwargs.pop("headers", {}) or {})
        timeout = kwargs.pop("timeout", 120)
        for attempt in range(max_retries):
            used_tok, auth_hdr = self._current_token_and_header()
            req_headers = {**auth_hdr, **headers}
            try:
                resp = self.session.request(method, url, headers=req_headers, timeout=timeout, **kwargs)
            except Exception:
                if attempt == max_retries - 1:
                    raise
                time.sleep(min(30, 2 ** attempt))
                continue
            if resp.status_code == 401 and self._handle_401(used_tok) and attempt < max_retries - 1:
                continue
            if resp.status_code in TRANSIENT_STATUS_CODES and attempt < max_retries - 1:
                time.sleep(min(30, 2 ** attempt))
                continue
            return resp
        return resp

    def verify_auth(self) -> dict[str, Any]:
        """Validate the token immediately at startup and print the authenticated Drive user."""
        resp = self._request("GET", DRIVE_ABOUT_URL, params={"fields": "user(emailAddress,displayName)"})
        resp.raise_for_status()
        user = resp.json().get("user", {})
        email = user.get("emailAddress") or "unknown"
        name = user.get("displayName") or email
        print(f"[drive] Authenticated as: {name} <{email}>")
        return user

    def _find_folder_id(self, name: str, parent_id: str) -> Optional[str]:
        cache_key = (parent_id, name)
        if cache_key in self._folder_cache:
            return self._folder_cache[cache_key]

        q = (
            f"name = '{_escape_drive_q(name)}' and '{parent_id}' in parents "
            "and mimeType = 'application/vnd.google-apps.folder' and trashed = false"
        )
        resp = self._request(
            "GET",
            DRIVE_FILES_URL,
            params={"q": q, "fields": "files(id,name)", "supportsAllDrives": "true", "includeItemsFromAllDrives": "true"},
        )
        resp.raise_for_status()
        files = resp.json().get("files", [])
        if files:
            fid = files[0]["id"]
            self._folder_cache[cache_key] = fid
            return fid
        return None

    def _get_or_create_folder(self, name: str, parent_id: str) -> str:
        existing_id = self._find_folder_id(name, parent_id)
        if existing_id is not None:
            return existing_id

        cache_key = (parent_id, name)
        create_resp = self._request(
            "POST",
            DRIVE_FILES_URL,
            params={"fields": "id,name", "supportsAllDrives": "true"},
            json={
                "name": name,
                "mimeType": "application/vnd.google-apps.folder",
                "parents": [parent_id],
            },
        )
        create_resp.raise_for_status()
        fid = create_resp.json()["id"]
        self._folder_cache[cache_key] = fid
        return fid

    def has_remote_file(self, rel_path: Path) -> Optional[dict[str, Any]]:
        """Read-only lookup checks if `<drive_root>/<rel_path>` already exists on Drive without creating folders."""
        with self._folder_lock:
            cur_id = self._target_root_id
            if cur_id is None:
                cur_id = self.root_folder_id or "root"
                if self.root_folder_id is None and self.drive_folder:
                    for part in [p for p in self.drive_folder.split("/") if p]:
                        cur_id = self._find_folder_id(part, cur_id)
                        if cur_id is None:
                            return None
                self._target_root_id = cur_id

            parent_id = cur_id
            rel_parent = rel_path.parent.as_posix()
            if rel_parent != ".":
                for part in [p for p in rel_parent.replace("\\", "/").split("/") if p and p != "."]:
                    parent_id = self._find_folder_id(part, parent_id)
                    if parent_id is None:
                        return None

        meta = self.find_existing_file(rel_path.name, parent_id)
        if meta and int(meta.get("size") or 0) > 0:
            return meta
        return None

    def ensure_folder_path(self, rel_dir: str) -> str:
        """Resolve or create nested Drive folders under target root and return leaf folder ID."""
        with self._folder_lock:
            if self._target_root_id is None:
                cur_id = self.root_folder_id or "root"
                if self.root_folder_id is None and self.drive_folder:
                    for part in [p for p in self.drive_folder.split("/") if p]:
                        cur_id = self._get_or_create_folder(part, cur_id)
                self._target_root_id = cur_id

            parent_id = self._target_root_id
            for part in [p for p in rel_dir.replace("\\", "/").split("/") if p and p != "."]:
                parent_id = self._get_or_create_folder(part, parent_id)
            return parent_id

    def find_existing_file(self, name: str, parent_id: str) -> Optional[dict[str, Any]]:
        q = f"name = '{_escape_drive_q(name)}' and '{parent_id}' in parents and trashed = false"
        resp = self._request(
            "GET",
            DRIVE_FILES_URL,
            params={
                "q": q,
                "fields": "files(id,name,size,md5Checksum)",
                "supportsAllDrives": "true",
                "includeItemsFromAllDrives": "true",
            },
        )
        resp.raise_for_status()
        files = resp.json().get("files", [])
        return files[0] if files else None

    def _query_resume_offset(self, session_uri: str, total_size: int) -> int:
        resp = self._request(
            "PUT",
            session_uri,
            headers={"Content-Length": "0", "Content-Range": f"bytes */{total_size}"},
        )
        if resp.status_code == 308:
            parsed = _parse_range_end(resp.headers.get("Range", ""))
            return parsed if parsed is not None else 0
        if resp.status_code in (200, 201):
            return total_size
        resp.raise_for_status()
        return 0

    def upload_file(self, local_path: Path, rel_path: Path, force: bool = False) -> tuple[bool, dict[str, Any]]:
        """Upload `local_path` to `<drive_root>/<rel_path>`. Returns (uploaded_now, drive_meta)."""
        total_size = local_path.stat().st_size
        if total_size <= 0:
            raise ValueError(f"Refusing to upload empty file: {local_path}")

        rel_parent = rel_path.parent.as_posix()
        parent_id = self.ensure_folder_path("" if rel_parent == "." else rel_parent)
        existing = self.find_existing_file(rel_path.name, parent_id)

        if existing and not force and str(existing.get("size", "")) == str(total_size):
            print(f"[stage:transferred] {rel_path.name} | already on Google Drive ({format_bytes(total_size)}, skipped)", flush=True)
            return False, existing

        if existing:
            init_method = "PATCH"
            init_url = f"{DRIVE_UPLOAD_URL}/{existing['id']}?uploadType=resumable&fields=id,name,size,md5Checksum&supportsAllDrives=true"
            meta_body = {"name": rel_path.name}
        else:
            init_method = "POST"
            init_url = f"{DRIVE_UPLOAD_URL}?uploadType=resumable&fields=id,name,size,md5Checksum&supportsAllDrives=true"
            meta_body = {"name": rel_path.name, "parents": [parent_id]}

        init_resp = self._request(
            init_method,
            init_url,
            headers={
                "Content-Type": "application/json; charset=UTF-8",
                "X-Upload-Content-Type": "application/octet-stream",
                "X-Upload-Content-Length": str(total_size),
            },
            json=meta_body,
        )
        init_resp.raise_for_status()
        session_uri = init_resp.headers.get("Location")
        if not session_uri:
            raise RuntimeError(f"Google Drive did not return a resumable upload Location header for {rel_path}.")

        print(f"[stage:transferring] {rel_path.name} | {format_bytes(total_size)} -> Google Drive", flush=True)
        offset = 0
        last_log_pct = -5.0
        up_start = time.monotonic()
        last_log_t = up_start
        last_log_bytes = 0
        ema_bps: float | None = None
        with local_path.open("rb") as f:
            while offset < total_size:
                f.seek(offset)
                chunk = f.read(self.chunk_bytes)
                if not chunk:
                    break
                end_byte = offset + len(chunk) - 1
                headers = {
                    "Content-Length": str(len(chunk)),
                    "Content-Range": f"bytes {offset}-{end_byte}/{total_size}",
                }

                uploaded_chunk = False
                for attempt in range(6):
                    used_tok, auth_hdr = self._current_token_and_header()
                    try:
                        put_resp = self.session.put(
                            session_uri,
                            headers={**auth_hdr, **headers},
                            data=chunk,
                            timeout=300,
                        )
                    except Exception:
                        if attempt == 5:
                            raise
                        time.sleep(min(32, 2 ** attempt))
                        offset = self._query_resume_offset(session_uri, total_size)
                        break

                    if put_resp.status_code in (200, 201):
                        drive_meta = put_resp.json()
                        remote_size = int(drive_meta.get("size", -1))
                        if remote_size != total_size:
                            raise RuntimeError(
                                f"Upload size mismatch for {rel_path.name}: local={total_size}, drive={remote_size}"
                            )
                        up_elapsed = max(1e-6, time.monotonic() - up_start)
                        avg_mbs = total_size / (up_elapsed * 1024 * 1024)
                        print(
                            f"[stage:transferred] {rel_path.name} | 100.0% ({format_bytes(total_size)}) "
                            f"in {format_eta(up_elapsed)} | avg {avg_mbs:.2f} MB/s (id={drive_meta.get('id')})",
                            flush=True,
                        )
                        return True, drive_meta

                    if put_resp.status_code == 308:
                        next_offset = _parse_range_end(put_resp.headers.get("Range", ""))
                        offset = next_offset if next_offset is not None else (end_byte + 1)
                        pct = (offset * 100.0) / total_size
                        now = time.monotonic()
                        if pct >= last_log_pct + 5.0 or (now - last_log_t) >= 5.0:
                            dt_s = max(1e-6, now - last_log_t)
                            inst_bps = max(0.0, (offset - last_log_bytes) / dt_s)
                            ema_bps = inst_bps if ema_bps is None else (0.35 * inst_bps + 0.65 * ema_bps)
                            eff_bps = ema_bps if ema_bps > 0 else (offset / max(1e-6, now - up_start))
                            speed_mbs = eff_bps / (1024 * 1024)
                            eta_s = (total_size - offset) / eff_bps if (eff_bps > 0 and offset < total_size) else None
                            print(
                                f"[transferring] {rel_path.name} | {pct:5.1f}% ({format_bytes(offset)} / {format_bytes(total_size)}) "
                                f"| {speed_mbs:.2f} MB/s | ETA {format_eta(eta_s)}",
                                flush=True,
                            )
                            last_log_pct = pct
                            last_log_t = now
                            last_log_bytes = offset
                        uploaded_chunk = True
                        break

                    if put_resp.status_code == 401 and self._handle_401(used_tok) and attempt < 5:
                        continue

                    if put_resp.status_code in TRANSIENT_STATUS_CODES and attempt < 5:
                        time.sleep(min(32, 2 ** attempt))
                        offset = self._query_resume_offset(session_uri, total_size)
                        break

                    put_resp.raise_for_status()

                if not uploaded_chunk and offset >= total_size:
                    break

        raise RuntimeError(f"Resumable upload ended unexpectedly before completion for {rel_path}.")


def resolve_drive_uploader(args: argparse.Namespace) -> GoogleDriveUploader:
    """Resolve Google Drive access token strictly for this session (CLI/env/prompt, zero disk cache)."""
    raw_token = args.drive_token or os.environ.get("GOOGLE_DRIVE_TOKEN", "").strip() or None
    yes_mode = bool(getattr(args, "yes", False))
    interactive = (not args.non_interactive) and (sys.stdin.isatty() or yes_mode)

    if not raw_token:
        if args.non_interactive or (not sys.stdin.isatty() and not yes_mode):
            raise RuntimeError(
                "Missing Google Drive access token in non-interactive mode. Pass --drive-token <ya29...> or set os.environ['GOOGLE_DRIVE_TOKEN']."
            )
        _print_oauth_playground_help()
        raw_token = prompt_drive_token("Paste Google Drive OAuth Access Token starting with 'ya29.' (Example: ya29.a0AfH6SM...)")

    token = normalize_drive_token(raw_token)
    folder = args.drive_folder or (
        "AIWP_data/datasets"
        if (not sys.stdin.isatty() or yes_mode or args.non_interactive)
        else prompt_text(
            "Target Google Drive folder path inside My Drive (Example: AIWP_data/datasets)",
            default="AIWP_data/datasets",
        )
    )

    refresh_cb = (
        (lambda: prompt_drive_token("\n[auth] Google Drive token expired (401). Paste a fresh Access Token (ya29...) to resume"))
        if (not args.non_interactive)
        else None
    )
    uploader = GoogleDriveUploader(
        token=token,
        drive_folder=folder,
        root_folder_id=args.drive_folder_id,
        chunk_bytes=args.chunk_mb * 1024 * 1024,
        token_refresh_fn=refresh_cb,
    )
    uploader.verify_auth()
    return uploader


def find_existing_untransferred_files(
    datasets_dir: Path,
    years: list[int],
    months: list[str],
    profile: str,
    include_tracked_transferred: bool = False,
) -> list[tuple[Path, tuple[int, str, str]]]:
    """Find complete local GRIBs matching `(years, months, profile)` not yet marked transferred (or all if overridden)."""
    cfg = DATA_PROFILES[profile]
    pending: list[tuple[Path, tuple[int, str, str]]] = []
    seen: set[Path] = set()

    if cfg["include_static"]:
        static_p = datasets_dir / "era5_static_025.grib"
        if is_nonempty(static_p) and (include_tracked_transferred or not get_tracking_status(2017, "01", "static")[1]):
            seen.add(static_p.resolve())
            pending.append((static_p, (2017, "static", "01")))

    for y in years:
        for m in months:
            sp = resolve_single_grib(datasets_dir, y, m)
            if is_nonempty(sp) and sp.resolve() not in seen and (include_tracked_transferred or not get_tracking_status(y, m, "single")[1]):
                seen.add(sp.resolve())
                pending.append((sp, (y, "single", m)))

            pp = datasets_dir / "pressure_levels" / str(y) / f"era5_pressure_{y}_{m}.grib"
            if is_nonempty(pp) and pp.resolve() not in seen and (include_tracked_transferred or not get_tracking_status(y, m, "pressure")[1]):
                seen.add(pp.resolve())
                pending.append((pp, (y, "pressure", m)))

    return pending


def _expected_rel_entries(years: list[int], months: list[str], profile: str) -> list[tuple[Path, tuple[int, str, str]]]:
    cfg = DATA_PROFILES[profile]
    entries: list[tuple[Path, tuple[int, str, str]]] = []
    if cfg["include_static"]:
        entries.append((Path("era5_static_025.grib"), (2017, "static", "01")))
    for y in years:
        y_str = str(y)
        for m in months:
            entries.append((Path("single_levels") / y_str / f"era5_single_{y}_{m}.grib", (y, "single", m)))
            entries.append((Path("pressure_levels") / y_str / f"era5_pressure_{y}_{m}.grib", (y, "pressure", m)))
    return entries


def sync_existing_remote_to_tracking(
    uploader: GoogleDriveUploader,
    years: list[int],
    months: list[str],
    profile: str,
) -> int:
    """Check Drive for already-uploaded target files so restarted Colab VMs skip re-downloading them."""
    marked = 0
    for rel_path, (yr, kind, m) in _expected_rel_entries(years, months, profile):
        if get_tracking_status(yr, m, kind)[1]:
            continue
        meta = uploader.has_remote_file(rel_path)
        if meta is not None:
            mark_transferred(yr, m, kind)
            marked += 1
            print(f"[drive:resume] Already on Google Drive, skipping CDS download: {rel_path.name} ({format_bytes(int(meta['size']))})", flush=True)
    return marked


def run_download_and_transfer(
    years: list[int],
    months: list[str],
    profile: str,
    datasets_dir: Path,
    uploader: GoogleDriveUploader | None,
    download_workers: int = 6,
    upload_workers: int = 2,
    ignore_tracking: bool = False,
    force: bool = False,
    cds_key: str | None = None,
    delete_after_upload: bool = False,
    upload_existing: bool = True,
    sequential: bool = False,
    dry_run: bool = False,
    non_interactive: bool = False,
    yes: bool = False,
    download_fn: Callable[..., bool] = submit_downloads,
) -> bool:
    """Download ERA5 GRIBs and immediately upload each completed file to Google Drive."""
    if uploader is not None and not dry_run and not force and not ignore_tracking:
        sync_existing_remote_to_tracking(uploader, years, months, profile)

    existing_local = (
        find_existing_untransferred_files(
            datasets_dir,
            years,
            months,
            profile,
            include_tracked_transferred=(ignore_tracking or force),
        )
        if upload_existing
        else []
    )

    if dry_run:
        if existing_local:
            print(f"[dry-run] Would upload {len(existing_local)} already-downloaded file(s) to Google Drive:")
            for p, _ in existing_local:
                print(f"  - {p}")
        return download_fn(
            years=years,
            months=months,
            profile=profile,
            max_workers=download_workers,
            dry_run=True,
            datasets_dir=datasets_dir,
            ignore_tracking=ignore_tracking,
            force=force,
            cds_key=cds_key,
            non_interactive=non_interactive,
        )

    assert uploader is not None
    queued_lock = threading.Lock()
    queued_paths: set[Path] = set()
    upload_futures: list[tuple[Path, Future]] = []
    stats = {"uploaded": 0, "skipped": 0}
    stats_lock = threading.Lock()

    def _upload_one(local_path: Path, meta: tuple[int, str, str]) -> None:
        yr, kind, m = meta
        try:
            rel_path = local_path.resolve().relative_to(datasets_dir.resolve())
        except ValueError:
            rel_path = Path(local_path.name)

        did_upload, _ = uploader.upload_file(local_path, rel_path, force=force)
        mark_transferred(yr, m, kind)
        with stats_lock:
            stats["uploaded" if did_upload else "skipped"] += 1
        if delete_after_upload and local_path.exists():
            local_path.unlink()
            print(f"[stage:cleanup] {local_path.name} | removed local copy after verified Drive transfer", flush=True)
        else:
            print(f"[stage:cleanup] {local_path.name} | skipped (kept local copy)", flush=True)

    with ThreadPoolExecutor(max_workers=max(1, upload_workers)) as upload_pool:
        def enqueue_upload(local_path: Path, meta: tuple[int, str, str]) -> None:
            rpath = local_path.resolve()
            with queued_lock:
                if rpath in queued_paths:
                    return
                queued_paths.add(rpath)
                fut = upload_pool.submit(_upload_one, local_path, meta)
                upload_futures.append((local_path, fut))
            if sequential:
                fut.result()

        if existing_local:
            print(f"\n[drive] Queueing {len(existing_local)} locally downloaded untransferred file(s)...")
            for p, meta in existing_local:
                enqueue_upload(p, meta)

        dl_kwargs = dict(
            years=years,
            months=months,
            profile=profile,
            max_workers=download_workers,
            dry_run=False,
            datasets_dir=datasets_dir,
            ignore_tracking=ignore_tracking,
            force=force,
            cds_key=cds_key,
            non_interactive=non_interactive,
            on_file_downloaded=enqueue_upload,
        )
        if yes:
            dl_kwargs["yes"] = True
        dl_ok = download_fn(**dl_kwargs)

        upload_errors: list[tuple[Path, Exception]] = []
        if upload_futures:
            print(f"\n=== Waiting for {len(upload_futures)} Google Drive transfer(s) to finish ===")
            fut_to_path = {fut: p for p, fut in upload_futures}
            for fut in as_completed(fut_to_path):
                p = fut_to_path[fut]
                try:
                    fut.result()
                except Exception as exc:
                    print(f"[ERROR] Drive transfer failed for {p.name}: {exc}")
                    upload_errors.append((p, exc))

    print(
        f"\n[summary] Drive transfers: uploaded={stats['uploaded']}, "
        f"skipped_existing={stats['skipped']}, failed={len(upload_errors)}"
    )
    return dl_ok and not upload_errors


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download ERA5 GRIBs from CDS and immediately transfer each completed file to Google Drive."
    )
    parser.add_argument("--years", type=str, default=None, help="all (2017-2026), range (2017-2020), or list (2017,2024)")
    parser.add_argument("--year", type=int, default=None, help="Single target year shortcut (e.g. 2017)")
    parser.add_argument("--months", type=str, default=None, help="all (01-12), range (01-06), or list (01,07)")
    parser.add_argument("--profile", choices=list(DATA_PROFILES.keys()), default=None)
    parser.add_argument("--datasets-dir", type=Path, default=ROOT_DIR / "datasets")
    parser.add_argument("--cds-key", type=str, default=None, help="36-char CDS API key")
    parser.add_argument("--drive-token", type=str, default=None, help="Google OAuth 2.0 Bearer access token (ya29...)")
    parser.add_argument("--drive-folder", type=str, default=None, help="Google Drive destination folder path (default: AIWP_data/datasets)")
    parser.add_argument("--drive-folder-id", type=str, default=None, help="Optional Google Drive parent folder ID")
    parser.add_argument("--workers", type=int, default=6, help="Concurrent CDS download workers (default: 6)")
    parser.add_argument("--upload-workers", type=int, default=2, help="Concurrent Drive upload workers (default: 2)")
    parser.add_argument("--chunk-mb", type=int, default=16, help="Drive resumable upload chunk size in MB (default: 16)")
    parser.add_argument("--delete-after-upload", action="store_true", help="Delete local GRIB copy after verified Drive upload")
    parser.add_argument("--sequential", action="store_true", help="Upload and clean up each downloaded file before starting next download (saves Colab disk)")
    parser.add_argument("--no-upload-existing", action="store_true", help="Only upload files downloaded in this run")
    parser.add_argument("--ignore-tracking", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("-y", "--yes", action="store_true", help="Skip confirmation prompts while allowing token/key prompts")
    parser.add_argument("--gui", action="store_true", help="Open desktop Tkinter GUI selector (dropdowns + clickable token links)")
    parser.add_argument("--no-gui", action="store_true", help="Force terminal text prompts instead of GUI")
    parser.add_argument("--non-interactive", action="store_true")
    args = parser.parse_args()

    missing_core = args.years is None and args.year is None and args.months is None and args.profile is None
    if not args.non_interactive and not args.yes and not args.dry_run and can_use_gui(force_gui=args.gui, no_gui=args.no_gui) and (args.gui or missing_core):
        try:
            picked = prompt_gui_form(
                title="AIWP_test — Download & Transfer ERA5 to Google Drive",
                instructions=(
                    "1. Click 'Open CDS Profile' -> copy 36-char UUID key (accept ERA5 Terms of Use once).\n"
                    "2. Click 'Open OAuth Playground' -> Step 1: Drive API v3 -> check https://www.googleapis.com/auth/drive -> Authorize APIs "
                    "-> sign into destination 5 TB Drive account -> Step 2: Exchange authorization code for tokens -> copy Access token (ya29...).\n"
                    "3. Pick Years, Months, Profile from dropdowns and click Start."
                ),
                links=[
                    LinkButton("Open CDS Profile (Get CDS Key)", "https://cds.climate.copernicus.eu/profile"),
                    LinkButton("Open OAuth Playground (Get ya29 Token)", "https://developers.google.com/oauthplayground/"),
                ],
                fields=[
                    FormField("years", "Years", "combo", default=args.years or (str(args.year) if args.year else "2017"),
                              options=["2017", "2018", "2019", "2020", "2021", "2022", "2023", "2024", "2025", "2026", "all"],
                              help_text="Example: '2017', '2017-2020', or 'all' (Default: 2017)"),
                    FormField("months", "Months", "combo", default=args.months or "12",
                              options=["12", "01", "02", "03", "04", "05", "06", "07", "08", "09", "10", "11", "01-03", "all"],
                              help_text="Example: '12' (Dec), '01-03', or 'all' (Default: 12)"),
                    FormField("profile", "Data Profile", "combo", default=args.profile or "all",
                              options=list(DATA_PROFILES.keys()), readonly_combo=True,
                              help_text="'all' downloads complete superset for GraphCast + FourCastNet + Pangu (Default: all)"),
                    FormField("datasets_dir", "Local Datasets / Staging Dir", "dir", default=str(args.datasets_dir),
                              help_text="Folder containing or staging local GRIBs (Example: D:\\era5_datasets or ./datasets)"),
                    FormField("cds_key", "CDS API Key (36-char UUID)", "secret", default=args.cds_key or os.environ.get("CDSAPI_KEY", ""),
                              help_text="Paste 36-char UUID without 'uid:' (Example: 12345678-1234-5678-9abc-123456789abc)"),
                    FormField("drive_token", "Google Drive Token (ya29...)", "secret",
                              default=args.drive_token or os.environ.get("GOOGLE_DRIVE_TOKEN", ""),
                              help_text="Paste OAuth Access Token starting with 'ya29.' (Example: ya29.a0AfH6SM...; refreshes cleanly after 1h)"),
                    FormField("drive_folder", "Target Drive Folder", "entry", default=args.drive_folder or "AIWP_data/datasets",
                              help_text="Folder inside target Google Drive My Drive (Default: AIWP_data/datasets)"),
                    FormField("sequential", "Sequential upload & delete before next download (saves disk)", "bool",
                              default=args.sequential or True),
                    FormField("delete_after_upload", "Delete local GRIB copy after verified Drive upload", "bool",
                              default=args.delete_after_upload),
                ],
                submit_label="Start Download & Drive Transfer",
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
            if picked["drive_token"]:
                args.drive_token = picked["drive_token"]
            args.drive_folder = picked["drive_folder"] or "AIWP_data/datasets"
            args.sequential = bool(picked["sequential"])
            args.delete_after_upload = bool(picked["delete_after_upload"])
            args.yes = True
        except GuiUnavailableError:
            pass

    plan = resolve_download_plan(
        datasets_dir=args.datasets_dir,
        years_arg=args.years,
        year_arg=args.year,
        months_arg=args.months,
        profile_arg=args.profile,
        workers=args.workers,
        non_interactive=args.non_interactive,
        yes=args.yes,
        confirm_label="Proceed with CDS download + Google Drive transfer?",
    )
    if plan is None:
        return 0
    years, months, profile = plan

    delete_after_upload = args.delete_after_upload
    if not args.non_interactive and not args.yes and not delete_after_upload and not args.dry_run:
        delete_after_upload = prompt_confirm(
            "Delete each local GRIB copy after verified upload to Google Drive (saves local disk)?",
            default=False,
        )

    uploader = None
    if not args.dry_run:
        ensure_cdsapi()
        ensure_cds_credentials(cds_key=args.cds_key, non_interactive=args.non_interactive)
        uploader = resolve_drive_uploader(args)

    ok = run_download_and_transfer(
        years=years,
        months=months,
        profile=profile,
        datasets_dir=args.datasets_dir,
        uploader=uploader,
        download_workers=args.workers,
        upload_workers=args.upload_workers,
        ignore_tracking=args.ignore_tracking,
        force=args.force,
        cds_key=args.cds_key,
        delete_after_upload=delete_after_upload,
        upload_existing=not args.no_upload_existing,
        sequential=args.sequential,
        dry_run=args.dry_run,
        non_interactive=args.non_interactive,
        yes=args.yes,
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
