"""Download ERA5 datasets (via submit_cds_year) and stream each file to Google Drive as soon as it finishes.

Workflow:
  1. Prompts for (or reads CLI flags) target years, months, and ERA5 profile.
  2. Resolves CDS API key and Google Drive destination/auth (prompts interactively if needed):
       - Google Drive REST API v3 (OAuth Desktop `client_secrets.json` / Client ID+Secret,
         Bearer access token, or Service Account JSON) with resumable chunked uploads, OR
       - Local/mounted Google Drive folder (Google Drive for Desktop on Windows or `/content/drive` on Colab).
  3. Queues any locally completed untransferred files matching the plan, AND hooks into
     `submit_cds_year.submit_downloads(..., on_file_downloaded=...)` so every GRIB file
     starts uploading to Google Drive the moment it completes locally.
  4. Verifies uploaded byte size, marks `transferred=True` in `era5_tracking.json`, and
     optionally removes the local GRIB copy (`--delete-after-upload`) to save local disk space.
"""

from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
import getpass
import json
import os
from pathlib import Path
import re
import shutil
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
    is_nonempty,
    prompt_choice,
    prompt_confirm,
    prompt_text,
    resolve_single_grib,
)
from common.submit_cds_year import resolve_download_plan, submit_downloads
from common.track_era5 import get_tracking_status, mark_transferred

DRIVE_SCOPES = ["https://www.googleapis.com/auth/drive"]
DRIVE_FILES_URL = "https://www.googleapis.com/drive/v3/files"
DRIVE_UPLOAD_URL = "https://www.googleapis.com/upload/drive/v3/files"
DEFAULT_CHUNK_BYTES = 16 * 1024 * 1024  # 16 MB (must be a multiple of 256 KB)
TRANSIENT_STATUS_CODES = {429, 500, 502, 503, 504}


def ensure_gdrive_deps() -> None:
    """Ensure `requests`, `google-auth`, and `google-auth-oauthlib` are importable."""
    missing: list[str] = []
    for mod, pkg in (
        ("requests", "requests>=2.31.0"),
        ("google.auth", "google-auth>=2.20.0"),
        ("google_auth_oauthlib", "google-auth-oauthlib>=1.0.0"),
    ):
        try:
            __import__(mod)
        except ImportError:
            missing.append(pkg)
    if missing:
        print(f"[setup] Installing Google Drive upload dependencies ({', '.join(missing)})...")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=True)


def _escape_drive_q(value: str) -> str:
    return value.replace("\\", "\\\\").replace("'", "\\'")


def _detect_local_drive_mounts() -> list[Path]:
    """Detect already-mounted Google Drive folders on Colab or Windows Google Drive for Desktop."""
    candidates: list[Path] = []
    colab_drive = Path("/content/drive/MyDrive")
    if colab_drive.exists():
        candidates.append(colab_drive)
    if sys.platform.startswith("win"):
        for letter in "GHIJKLMNOPQRSTUVWXYZDEF":
            p = Path(f"{letter}:/My Drive")
            if p.exists():
                candidates.append(p)
    return candidates


def _load_oauth_credentials(
    auth_file: Path | None = None,
    access_token: str | None = None,
    client_id: str | None = None,
    client_secret: str | None = None,
) -> Any:
    """Resolve Google OAuth2 / Service Account credentials strictly in memory for this run (no disk token cache)."""
    ensure_gdrive_deps()
    from google.oauth2 import credentials as oauth_creds
    from google.oauth2 import service_account
    from google_auth_oauthlib.flow import InstalledAppFlow

    if access_token:
        return oauth_creds.Credentials(token=access_token.strip(), scopes=DRIVE_SCOPES)

    if auth_file is not None:
        raw = json.loads(auth_file.read_text(encoding="utf-8"))
        if raw.get("type") == "service_account":
            return service_account.Credentials.from_service_account_file(str(auth_file), scopes=DRIVE_SCOPES)
        flow = InstalledAppFlow.from_client_secrets_file(str(auth_file), scopes=DRIVE_SCOPES)
        return flow.run_local_server(port=0)

    if client_id and client_secret:
        client_config = {
            "installed": {
                "client_id": client_id.strip(),
                "client_secret": client_secret.strip(),
                "auth_uri": "https://accounts.google.com/o/oauth2/auth",
                "token_uri": "https://oauth2.googleapis.com/token",
                "redirect_uris": ["http://localhost"],
            }
        }
        flow = InstalledAppFlow.from_client_config(client_config, scopes=DRIVE_SCOPES)
        return flow.run_local_server(port=0)

    raise RuntimeError("No Google Drive credentials provided.")


def _parse_range_end(range_header: str) -> Optional[int]:
    """Parse Drive `Range: bytes=0-<end>` header and return next byte offset (`end + 1`)."""
    m = re.search(r"bytes=\d+-(\d+)", range_header or "")
    return int(m.group(1)) + 1 if m else None


class GoogleDriveUploader:
    """Resumable chunked Google Drive API v3 uploader with folder creation and size verification."""

    def __init__(
        self,
        credentials: Any,
        drive_folder: str = "AIWP_data/datasets",
        root_folder_id: str | None = None,
        chunk_bytes: int = DEFAULT_CHUNK_BYTES,
        session: Any | None = None,
    ) -> None:
        if chunk_bytes <= 0 or chunk_bytes % (256 * 1024) != 0:
            raise ValueError("chunk_bytes must be a positive multiple of 256 KB (262144 bytes).")
        self.credentials = credentials
        self.drive_folder = drive_folder.strip().strip("/")
        self.root_folder_id = root_folder_id
        self.chunk_bytes = chunk_bytes
        if session is None:
            import requests
            self.session = requests.Session()
        else:
            self.session = session
        self._auth_lock = threading.Lock()
        self._folder_lock = threading.Lock()
        self._folder_cache: dict[tuple[str, str], str] = {}
        self._target_root_id: Optional[str] = None

    def _auth_header(self) -> dict[str, str]:
        with self._auth_lock:
            if getattr(self.credentials, "expired", False) and getattr(self.credentials, "refresh_token", None):
                from google.auth.transport.requests import Request
                self.credentials.refresh(Request())
            token = getattr(self.credentials, "token", None)
            if not token:
                from google.auth.transport.requests import Request
                self.credentials.refresh(Request())
                token = self.credentials.token
            return {"Authorization": f"Bearer {token}"}

    def _request(self, method: str, url: str, max_retries: int = 5, **kwargs: Any) -> Any:
        headers = dict(kwargs.pop("headers", {}) or {})
        for attempt in range(max_retries):
            req_headers = {**self._auth_header(), **headers}
            try:
                resp = self.session.request(method, url, headers=req_headers, timeout=kwargs.pop("timeout", 120), **kwargs)
            except Exception:
                if attempt == max_retries - 1:
                    raise
                time.sleep(min(30, 2 ** attempt))
                continue
            if resp.status_code == 401 and getattr(self.credentials, "refresh_token", None) and attempt == 0:
                with self._auth_lock:
                    from google.auth.transport.requests import Request
                    self.credentials.refresh(Request())
                continue
            if resp.status_code in TRANSIENT_STATUS_CODES and attempt < max_retries - 1:
                time.sleep(min(30, 2 ** attempt))
                continue
            return resp
        return resp

    def _get_or_create_folder(self, name: str, parent_id: str) -> str:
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
            print(f"[skip-drive] {rel_path.as_posix()} already on Google Drive ({total_size / (1024 ** 2):.1f} MB)")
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

        print(f"[drive-up] {rel_path.as_posix()} ({total_size / (1024 ** 2):.1f} MB) -> Google Drive")
        offset = 0
        last_log_pct = -10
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
                    try:
                        put_resp = self.session.put(
                            session_uri,
                            headers={**self._auth_header(), **headers},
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
                        print(f"[drive-ok] {rel_path.as_posix()} ({total_size / (1024 ** 2):.1f} MB, id={drive_meta.get('id')})")
                        return True, drive_meta

                    if put_resp.status_code == 308:
                        next_offset = _parse_range_end(put_resp.headers.get("Range", ""))
                        offset = next_offset if next_offset is not None else (end_byte + 1)
                        pct = int((offset * 100) / total_size)
                        if pct >= last_log_pct + 20:
                            print(f"  [{rel_path.name}] {pct}% ({offset / (1024 ** 3):.2f}/{total_size / (1024 ** 3):.2f} GB)")
                            last_log_pct = pct
                        uploaded_chunk = True
                        break

                    if put_resp.status_code == 401 and getattr(self.credentials, "refresh_token", None) and attempt < 5:
                        with self._auth_lock:
                            from google.auth.transport.requests import Request
                            self.credentials.refresh(Request())
                        continue

                    if put_resp.status_code in TRANSIENT_STATUS_CODES and attempt < 5:
                        time.sleep(min(32, 2 ** attempt))
                        offset = self._query_resume_offset(session_uri, total_size)
                        break

                    put_resp.raise_for_status()

                if not uploaded_chunk and offset >= total_size:
                    break

        raise RuntimeError(f"Resumable upload ended unexpectedly before completion for {rel_path}.")


class MountedDriveUploader:
    """Copy completed GRIBs atomically into a local/mounted Google Drive folder."""

    def __init__(self, drive_root: Path) -> None:
        self.drive_root = drive_root

    def upload_file(self, local_path: Path, rel_path: Path, force: bool = False) -> tuple[bool, dict[str, Any]]:
        total_size = local_path.stat().st_size
        if total_size <= 0:
            raise ValueError(f"Refusing to transfer empty file: {local_path}")
        dest = self.drive_root / rel_path
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not force and dest.exists() and dest.stat().st_size == total_size:
            print(f"[skip-drive] {rel_path.as_posix()} already at {dest}")
            return False, {"path": str(dest), "size": total_size}

        part = dest.with_suffix(dest.suffix + ".part")
        print(f"[drive-cp] {local_path.name} -> {dest}")
        shutil.copy2(local_path, part)
        part.replace(dest)
        if dest.stat().st_size != total_size:
            raise RuntimeError(f"Copied size mismatch at {dest}")
        print(f"[drive-ok] {rel_path.as_posix()} -> {dest}")
        return True, {"path": str(dest), "size": total_size}


def resolve_drive_uploader(args: argparse.Namespace) -> GoogleDriveUploader | MountedDriveUploader:
    """Resolve Google Drive backend + credentials explicitly for this run (no cached tokens/files)."""
    if args.drive_dir is not None:
        args.drive_dir.mkdir(parents=True, exist_ok=True)
        return MountedDriveUploader(args.drive_dir)

    if args.drive_token or args.drive_auth_file is not None:
        creds = _load_oauth_credentials(
            auth_file=args.drive_auth_file,
            access_token=args.drive_token or None,
        )
        folder = args.drive_folder or "AIWP_data/datasets"
        return GoogleDriveUploader(
            credentials=creds,
            drive_folder=folder,
            root_folder_id=args.drive_folder_id,
            chunk_bytes=args.chunk_mb * 1024 * 1024,
        )

    mounts = _detect_local_drive_mounts()
    if args.non_interactive or not sys.stdin.isatty():
        if mounts:
            target = mounts[0] / "AIWP_data" / "datasets"
            target.mkdir(parents=True, exist_ok=True)
            print(f"[drive] Using detected Google Drive mount: {target}")
            return MountedDriveUploader(target)
        raise RuntimeError(
            "Missing Google Drive credentials in non-interactive mode. "
            "Pass --drive-dir, --drive-auth-file <client_secrets.json>, or --drive-token <ya29...>."
        )

    print("\n=== Google Drive Authentication (Per-Run, No Credential Caching) ===")
    print("Note: Google Drive uploads require OAuth 2.0 (a read-only AIza... API key cannot upload to My Drive).")
    print("Tip : For Desktop OAuth JSON: Google Cloud Console -> Enable Google Drive API -> Credentials -> OAuth Client ID (Desktop).")

    options = [
        ("oauth_file", "Path to OAuth Desktop client_secrets.json (browser login for this run, not cached)"),
        ("oauth_manual", "Paste OAuth Client ID + Client Secret directly (browser login for this run, not cached)"),
        ("access_token", "Paste an OAuth 2.0 Bearer access token (ya29..., e.g. from OAuth Playground)"),
        ("mounted_dir", "Use a local/mounted Google Drive folder (e.g. G:\\My Drive\\AIWP_data\\datasets or /content/drive/MyDrive/...)"),
        ("service_account", "Path to Google Service Account JSON (for Shared Drives)"),
    ]
    default_choice = "mounted_dir" if mounts else "oauth_file"
    method = prompt_choice("Select Google Drive upload authentication method:", options, default_key=default_choice)

    if method == "mounted_dir":
        default_mount = str((mounts[0] / "AIWP_data" / "datasets") if mounts else Path("G:/My Drive/AIWP_data/datasets"))
        raw_dir = prompt_text("Local/mounted Google Drive destination folder", default=default_mount)
        drive_dir = Path(raw_dir)
        drive_dir.mkdir(parents=True, exist_ok=True)
        return MountedDriveUploader(drive_dir)

    if method == "oauth_file":
        p = Path(prompt_text("Path to client_secrets.json")).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"OAuth client secrets file not found: {p}")
        creds = _load_oauth_credentials(auth_file=p)
    elif method == "oauth_manual":
        cid = prompt_text("Google OAuth Client ID")
        csec = getpass.getpass("Google OAuth Client Secret: ").strip()
        if not csec:
            raise RuntimeError("Client Secret cannot be empty.")
        creds = _load_oauth_credentials(client_id=cid, client_secret=csec)
    elif method == "access_token":
        tok = getpass.getpass("Paste Google OAuth 2.0 Access Token (ya29...): ").strip()
        if not tok:
            raise RuntimeError("Access token cannot be empty.")
        creds = _load_oauth_credentials(access_token=tok)
    else:
        p = Path(prompt_text("Path to Service Account JSON")).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"Service account JSON not found: {p}")
        creds = _load_oauth_credentials(auth_file=p)

    folder = args.drive_folder or prompt_text("Target Google Drive folder path", default="AIWP_data/datasets")
    return GoogleDriveUploader(
        credentials=creds,
        drive_folder=folder,
        root_folder_id=args.drive_folder_id,
        chunk_bytes=args.chunk_mb * 1024 * 1024,
    )


def find_existing_untransferred_files(
    datasets_dir: Path,
    years: list[int],
    months: list[str],
    profile: str,
) -> list[tuple[Path, tuple[int, str, str]]]:
    """Find complete local GRIBs matching `(years, months, profile)` not yet marked transferred."""
    cfg = DATA_PROFILES[profile]
    pending: list[tuple[Path, tuple[int, str, str]]] = []
    seen: set[Path] = set()

    if cfg["include_static"]:
        static_p = datasets_dir / "era5_static_025.grib"
        if is_nonempty(static_p) and not get_tracking_status(2017, "01", "static")[1]:
            seen.add(static_p.resolve())
            pending.append((static_p, (2017, "static", "01")))

    for y in years:
        for m in months:
            sp = resolve_single_grib(datasets_dir, y, m)
            if is_nonempty(sp) and sp.resolve() not in seen and not get_tracking_status(y, m, "single")[1]:
                seen.add(sp.resolve())
                pending.append((sp, (y, "single", m)))

            pp = datasets_dir / "pressure_levels" / str(y) / f"era5_pressure_{y}_{m}.grib"
            if is_nonempty(pp) and pp.resolve() not in seen and not get_tracking_status(y, m, "pressure")[1]:
                seen.add(pp.resolve())
                pending.append((pp, (y, "pressure", m)))

    return pending


def run_download_and_transfer(
    years: list[int],
    months: list[str],
    profile: str,
    datasets_dir: Path,
    uploader: GoogleDriveUploader | MountedDriveUploader | None,
    download_workers: int = 6,
    upload_workers: int = 2,
    ignore_tracking: bool = False,
    force: bool = False,
    cds_key: str | None = None,
    delete_after_upload: bool = False,
    upload_existing: bool = True,
    dry_run: bool = False,
    non_interactive: bool = False,
    download_fn: Callable[..., bool] = submit_downloads,
) -> bool:
    """Download ERA5 GRIBs and immediately upload each completed file to Google Drive."""
    existing_local = (
        find_existing_untransferred_files(datasets_dir, years, months, profile)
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
            print(f"[cleanup] Removed local copy after verified Drive upload: {local_path}")

    with ThreadPoolExecutor(max_workers=max(1, upload_workers)) as upload_pool:
        def enqueue_upload(local_path: Path, meta: tuple[int, str, str]) -> None:
            rpath = local_path.resolve()
            with queued_lock:
                if rpath in queued_paths:
                    return
                queued_paths.add(rpath)
                upload_futures.append((local_path, upload_pool.submit(_upload_one, local_path, meta)))

        if existing_local:
            print(f"\n[drive] Queueing {len(existing_local)} locally downloaded untransferred file(s)...")
            for p, meta in existing_local:
                enqueue_upload(p, meta)

        dl_ok = download_fn(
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
    parser.add_argument("--drive-dir", type=Path, default=None, help="Mounted local Drive path (e.g. G:\\My Drive\\AIWP_data\\datasets)")
    parser.add_argument("--drive-folder", type=str, default=None, help="Google Drive destination folder path (default: AIWP_data/datasets)")
    parser.add_argument("--drive-folder-id", type=str, default=None, help="Optional Google Drive parent folder ID")
    parser.add_argument("--drive-auth-file", type=Path, default=None, help="OAuth Desktop client_secrets.json or Service Account JSON")
    parser.add_argument("--drive-token", type=str, default=None, help="OAuth 2.0 Bearer access token (ya29...)")
    parser.add_argument("--workers", type=int, default=6, help="Concurrent CDS download workers (default: 6)")
    parser.add_argument("--upload-workers", type=int, default=2, help="Concurrent Drive upload workers (default: 2)")
    parser.add_argument("--chunk-mb", type=int, default=16, help="Drive resumable upload chunk size in MB (default: 16)")
    parser.add_argument("--delete-after-upload", action="store_true", help="Delete local GRIB copy after verified Drive upload")
    parser.add_argument("--no-upload-existing", action="store_true", help="Only upload files downloaded in this run")
    parser.add_argument("--ignore-tracking", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--non-interactive", action="store_true")
    args = parser.parse_args()

    plan = resolve_download_plan(
        datasets_dir=args.datasets_dir,
        years_arg=args.years,
        year_arg=args.year,
        months_arg=args.months,
        profile_arg=args.profile,
        workers=args.workers,
        non_interactive=args.non_interactive,
        confirm_label="Proceed with CDS download + Google Drive transfer?",
    )
    if plan is None:
        return 0
    years, months, profile = plan

    delete_after_upload = args.delete_after_upload
    if not args.non_interactive and not delete_after_upload and not args.dry_run:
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
        dry_run=args.dry_run,
        non_interactive=args.non_interactive,
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
