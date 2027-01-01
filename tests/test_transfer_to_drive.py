"""Offline unit tests for common/transfer_to_drive.py (Drive resumable upload, mounted copy, and streaming hook)."""

from __future__ import annotations

from pathlib import Path
import sys
import types

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import common.submit_cds_year as scy
import common.track_era5 as trk
import common.transfer_to_drive as ttd


class _FakeResponse:
    def __init__(self, status_code: int, json_data=None, headers=None):
        self.status_code = status_code
        self._json = json_data or {}
        self.headers = headers or {}

    def json(self):
        return self._json

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class _FakeDriveSession:
    """Simulates Google Drive REST API v3 folders + resumable upload with 308 and transient 503."""

    def __init__(self, inject_503_once: bool = False):
        self.folders: dict[tuple[str, str], str] = {}
        self.files: dict[tuple[str, str], dict] = {}
        self.sessions: dict[str, dict] = {}
        self._counter = 0
        self.inject_503_once = inject_503_once
        self.put_calls = 0

    def request(self, method: str, url: str, headers=None, params=None, json=None, timeout=None):
        params = params or {}
        if method == "GET" and url == ttd.DRIVE_FILES_URL:
            q = params.get("q", "")
            # Parse simple "name = '...' and '...' in parents ..."
            name = q.split("name = '", 1)[1].split("'", 1)[0]
            parent = q.split("and '", 1)[1].split("' in parents", 1)[0]
            if "application/vnd.google-apps.folder" in q:
                fid = self.folders.get((parent, name))
                return _FakeResponse(200, {"files": [{"id": fid, "name": name}] if fid else []})
            fmeta = self.files.get((parent, name))
            return _FakeResponse(200, {"files": [fmeta] if fmeta else []})

        if method == "POST" and url == ttd.DRIVE_FILES_URL:
            self._counter += 1
            fid = f"folder-{self._counter}"
            parent = json["parents"][0]
            self.folders[(parent, json["name"])] = fid
            return _FakeResponse(200, {"id": fid, "name": json["name"]})

        if method == "POST" and url.startswith(ttd.DRIVE_UPLOAD_URL):
            self._counter += 1
            sid = f"https://upload.example/session/{self._counter}"
            self.sessions[sid] = {
                "name": json["name"],
                "parent": json["parents"][0],
                "buf": bytearray(),
            }
            return _FakeResponse(200, headers={"Location": sid})

        if method == "PUT" and url in self.sessions:
            return self.put(url, headers=headers, data=b"")

        raise AssertionError(f"Unexpected request: {method} {url}")

    def put(self, url: str, headers=None, data=b"", timeout=None):
        self.put_calls += 1
        sess = self.sessions[url]
        crange = (headers or {}).get("Content-Range", "")
        if crange.startswith("bytes */"):
            received = len(sess["buf"])
            if received == 0:
                return _FakeResponse(308, headers={})
            return _FakeResponse(308, headers={"Range": f"bytes=0-{received - 1}"})

        if self.inject_503_once:
            self.inject_503_once = False
            return _FakeResponse(503)

        span, total_s = crange.replace("bytes ", "").split("/", 1)
        start_b, end_b = [int(x) for x in span.split("-")]
        total_b = int(total_s)
        assert start_b == len(sess["buf"])
        assert len(data) == (end_b - start_b + 1)
        sess["buf"].extend(data)

        if len(sess["buf"]) < total_b:
            return _FakeResponse(308, headers={"Range": f"bytes=0-{end_b}"})

        meta = {
            "id": "file-123",
            "name": sess["name"],
            "size": str(len(sess["buf"])),
            "md5Checksum": "fake",
        }
        self.files[(sess["parent"], sess["name"])] = meta
        return _FakeResponse(200, json_data=meta)


def test_google_drive_resumable_upload_retry_and_skip(tmp_path, monkeypatch):
    monkeypatch.setattr(ttd.time, "sleep", lambda *_: None)
    creds = types.SimpleNamespace(expired=False, refresh_token=None, token="tok-1")
    fake_sess = _FakeDriveSession(inject_503_once=True)
    chunk_size = 256 * 1024
    uploader = ttd.GoogleDriveUploader(
        credentials=creds,
        drive_folder="AIWP_data/datasets",
        chunk_bytes=chunk_size,
        session=fake_sess,
    )

    src = tmp_path / "era5_pressure_2017_01.grib"
    payload = b"G" * (chunk_size + 12345)
    src.write_bytes(payload)
    rel = Path("pressure_levels/2017/era5_pressure_2017_01.grib")

    uploaded_now, meta = uploader.upload_file(src, rel)
    assert uploaded_now
    assert meta["id"] == "file-123"
    assert int(meta["size"]) == len(payload)
    # 1st PUT failed 503, 2nd queried offset, 3rd uploaded chunk 0, 4th uploaded tail chunk
    assert fake_sess.put_calls == 4

    # Re-uploading identical size skips transfer
    uploaded_again, _ = uploader.upload_file(src, rel)
    assert not uploaded_again


def test_mounted_drive_uploader_and_streaming_pipeline(tmp_path, monkeypatch):
    datasets_dir = tmp_path / "datasets"
    drive_dir = tmp_path / "my_drive" / "datasets"
    tfile = tmp_path / "era5_tracking.json"
    pending_file = tmp_path / "era5_pending_jobs.json"
    req_log = tmp_path / "era5_requested_years.json"

    monkeypatch.setattr(trk, "TRACKING_FILE", tfile)
    monkeypatch.setattr(scy, "PENDING_JOBS_FILE", pending_file)
    monkeypatch.setattr(scy, "REQUESTED_LOG", req_log)
    monkeypatch.setattr(scy, "mark_downloaded", lambda y, m, k: trk.mark_downloaded(y, m, k, path=tfile))
    monkeypatch.setattr(scy, "get_tracking_status", lambda y, m, k: trk.get_tracking_status(y, m, k, path=tfile))
    monkeypatch.setattr(scy, "sync_from_datasets", lambda d: {})
    monkeypatch.setattr(ttd, "mark_transferred", lambda y, m, k: trk.mark_transferred(y, m, k, path=tfile))
    monkeypatch.setattr(ttd, "get_tracking_status", lambda y, m, k: trk.get_tracking_status(y, m, k, path=tfile))
    monkeypatch.setattr(scy, "ensure_cdsapi", lambda: None)
    monkeypatch.setattr(scy, "ensure_cds_credentials", lambda **kw: None)
    monkeypatch.setattr(scy.socket, "getaddrinfo", lambda *a, **kw: [])

    # Pre-existing downloaded (but untransferred) single-level GRIB on disk
    existing_single = datasets_dir / "single_levels" / "2017" / "era5_single_2017_01.grib"
    existing_single.parent.mkdir(parents=True, exist_ok=True)
    existing_single.write_bytes(b"EXISTING_SINGLE")

    class _FakeRemote:
        def __init__(self, req_id: str):
            self.request_id = req_id
            self.status = "accepted"

        def download(self, target: str) -> str:
            Path(target).write_bytes(b"NEW_PRESSURE")
            return target

    class _FakeCDSClient:
        def __init__(self, wait_until_complete=True, quiet=False):
            self.client = types.SimpleNamespace(get_remote=lambda rid: (_ for _ in ()).throw(KeyError(rid)))
            self._n = 0

        def retrieve(self, dataset: str, request: dict):
            self._n += 1
            return _FakeRemote(f"job-{self._n}")

    monkeypatch.setitem(sys.modules, "cdsapi", types.SimpleNamespace(Client=_FakeCDSClient))

    uploader = ttd.MountedDriveUploader(drive_dir)
    ok = ttd.run_download_and_transfer(
        years=[2017],
        months=["01"],
        profile="pangu",
        datasets_dir=datasets_dir,
        uploader=uploader,
        download_workers=2,
        upload_workers=2,
        delete_after_upload=True,
        non_interactive=True,
    )
    assert ok
    # Both pre-existing single and newly downloaded pressure landed in Drive and tracking updated
    assert (drive_dir / "single_levels" / "2017" / "era5_single_2017_01.grib").read_bytes() == b"EXISTING_SINGLE"
    assert (drive_dir / "pressure_levels" / "2017" / "era5_pressure_2017_01.grib").read_bytes() == b"NEW_PRESSURE"
    # Local files deleted after verified upload
    assert not existing_single.exists()
    assert not (datasets_dir / "pressure_levels" / "2017" / "era5_pressure_2017_01.grib").exists()
    assert trk.get_tracking_status(2017, "01", "single", path=tfile) == (False, True)
    assert trk.get_tracking_status(2017, "01", "pressure", path=tfile) == (True, True)


def test_transfer_does_not_cache_or_autoload_drive_tokens(tmp_path, monkeypatch):
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("USERPROFILE", str(fake_home))
    (fake_home / ".aiwp_gdrive_token.json").write_text('{"token": "stale"}', encoding="utf-8")
    monkeypatch.setattr(ttd, "_detect_local_drive_mounts", lambda: [])

    args = types.SimpleNamespace(
        drive_dir=None,
        drive_token=None,
        drive_auth_file=None,
        drive_folder=None,
        drive_folder_id=None,
        chunk_mb=16,
        non_interactive=True,
    )
    with pytest.raises(RuntimeError, match="Missing Google Drive credentials"):
        ttd.resolve_drive_uploader(args)

    # Explicit access_token never writes a token cache file
    creds = ttd._load_oauth_credentials(access_token="ya29.ephemeral")
    assert creds.token == "ya29.ephemeral"
    assert not (fake_home / "client_secrets.json").exists()
