"""Offline unit tests for common/transfer_to_drive.py (Drive resumable upload, 401 refresh, and streaming hook)."""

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
    """Simulates Google Drive REST API v3 about/folders/resumable upload with 308, 401, and 503."""

    def __init__(self, inject_503_once: bool = False, valid_token: str = "tok-1", expire_after_put: bool = False):
        self.folders: dict[tuple[str, str], str] = {}
        self.files: dict[tuple[str, str], dict] = {}
        self.sessions: dict[str, dict] = {}
        self._counter = 0
        self.inject_503_once = inject_503_once
        self.valid_token = valid_token
        self.expire_after_put = expire_after_put
        self.put_calls = 0

    def _is_authed(self, headers: dict | None) -> bool:
        auth = (headers or {}).get("Authorization", "")
        return auth == f"Bearer {self.valid_token}"

    def request(self, method: str, url: str, headers=None, params=None, json=None, timeout=None):
        if not self._is_authed(headers):
            return _FakeResponse(401)
        params = params or {}

        if method == "GET" and url == ttd.DRIVE_ABOUT_URL:
            return _FakeResponse(200, {"user": {"emailAddress": "tester@example.com", "displayName": "Tester"}})

        if method == "GET" and url == ttd.DRIVE_FILES_URL:
            q = params.get("q", "")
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
        if not self._is_authed(headers):
            return _FakeResponse(401)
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

        if self.expire_after_put:
            self.expire_after_put = False
            self.valid_token = "tok-2"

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


def test_google_drive_resumable_upload_retry_and_skip(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(ttd.time, "sleep", lambda *_: None)
    fake_sess = _FakeDriveSession(inject_503_once=True, valid_token="tok-1")
    chunk_size = 256 * 1024
    uploader = ttd.GoogleDriveUploader(
        token="tok-1",
        drive_folder="AIWP_data/datasets",
        chunk_bytes=chunk_size,
        session=fake_sess,
    )
    user = uploader.verify_auth()
    assert user["emailAddress"] == "tester@example.com"

    src = tmp_path / "era5_pressure_2017_01.grib"
    payload = b"G" * (chunk_size + 12345)
    src.write_bytes(payload)
    rel = Path("pressure_levels/2017/era5_pressure_2017_01.grib")

    uploaded_now, meta = uploader.upload_file(src, rel)
    assert uploaded_now
    assert meta["id"] == "file-123"
    assert int(meta["size"]) == len(payload)
    assert fake_sess.put_calls == 4

    out = capsys.readouterr().out
    assert "[stage:transferring] era5_pressure_2017_01.grib" in out
    assert "[transferring] era5_pressure_2017_01.grib" in out
    assert "MB/s | ETA " in out
    assert "[stage:transferred] era5_pressure_2017_01.grib | 100.0%" in out

    uploaded_again, _ = uploader.upload_file(src, rel)
    assert not uploaded_again
    assert "[stage:transferred] era5_pressure_2017_01.grib | already on Google Drive" in capsys.readouterr().out


def test_google_drive_401_token_refresh_resumes_upload(tmp_path):
    fake_sess = _FakeDriveSession(valid_token="tok-1", expire_after_put=True)
    chunk_size = 256 * 1024
    prompts = {"count": 0}

    def refresh_fn() -> str:
        prompts["count"] += 1
        return "tok-2"

    uploader = ttd.GoogleDriveUploader(
        token="tok-1",
        drive_folder="AIWP_data/datasets",
        chunk_bytes=chunk_size,
        token_refresh_fn=refresh_fn,
        session=fake_sess,
    )

    src = tmp_path / "era5_single_2017_12.grib"
    payload = b"S" * (chunk_size + 5000)
    src.write_bytes(payload)

    uploaded_now, meta = uploader.upload_file(src, Path("single_levels/2017/era5_single_2017_12.grib"))
    assert uploaded_now
    assert int(meta["size"]) == len(payload)
    assert prompts["count"] == 1


def test_streaming_pipeline_with_existing_and_new_downloads(tmp_path, monkeypatch):
    datasets_dir = tmp_path / "datasets"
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

    fake_sess = _FakeDriveSession(valid_token="tok-1")
    uploader = ttd.GoogleDriveUploader(
        token="tok-1",
        drive_folder="AIWP_data/datasets",
        chunk_bytes=256 * 1024,
        session=fake_sess,
    )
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
    assert not existing_single.exists()
    assert not (datasets_dir / "pressure_levels" / "2017" / "era5_pressure_2017_01.grib").exists()
    assert trk.get_tracking_status(2017, "01", "single", path=tfile) == (False, True)
    assert trk.get_tracking_status(2017, "01", "pressure", path=tfile) == (True, True)


def test_token_normalization_and_no_disk_cache(tmp_path, monkeypatch):
    assert ttd.normalize_drive_token("Bearer ya29.abc123 ") == "ya29.abc123"
    with pytest.raises(ValueError, match="read-only Google API key"):
        ttd.normalize_drive_token("AIzaSyFakeReadOnlyKey")

    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("USERPROFILE", str(fake_home))
    monkeypatch.delenv("GOOGLE_DRIVE_TOKEN", raising=False)
    (fake_home / ".aiwp_gdrive_token.json").write_text('{"token": "stale"}', encoding="utf-8")

    args = types.SimpleNamespace(
        drive_token=None,
        drive_folder=None,
        drive_folder_id=None,
        chunk_mb=16,
        yes=False,
        non_interactive=True,
    )
    with pytest.raises(RuntimeError, match="Missing Google Drive access token"):
        ttd.resolve_drive_uploader(args)

    monkeypatch.setenv("GOOGLE_DRIVE_TOKEN", "ya29.session_env_tok")
    monkeypatch.setattr(ttd.GoogleDriveUploader, "verify_auth", lambda self: {"emailAddress": "tester@example.com"})
    uploader = ttd.resolve_drive_uploader(args)
    assert uploader._token == "ya29.session_env_tok"
    assert uploader._token_refresh_fn is None  # non_interactive disables prompts


def test_reset_tracking_and_ignore_tracking_upload_existing(tmp_path, monkeypatch):
    tfile = tmp_path / "era5_tracking.json"
    ds_dir = tmp_path / "datasets"
    s_file = ds_dir / "single_levels" / "2017" / "era5_single_2017_12.grib"
    s_file.parent.mkdir(parents=True, exist_ok=True)
    s_file.write_bytes(b"DEC_SINGLE")

    trk.mark_transferred(2017, "01", "single", path=tfile)
    data = trk.reset_tracking(datasets_dir=ds_dir, sync=True, path=tfile)
    assert "01" not in data.get("2017", {})
    assert data["2017"]["12"]["single_downloaded"] is True
    assert data["2017"]["12"]["single_transferred"] is False

    trk.mark_transferred(2017, "12", "single", path=tfile)
    monkeypatch.setattr(ttd, "get_tracking_status", lambda y, m, k: trk.get_tracking_status(y, m, k, path=tfile))
    assert ttd.find_existing_untransferred_files(ds_dir, [2017], ["12"], "pangu") == []
    found = ttd.find_existing_untransferred_files(
        ds_dir, [2017], ["12"], "pangu", include_tracked_transferred=True
    )
    assert [p for p, _ in found] == [s_file]

    trk.mark_downloaded(2017, "05", "single", path=tfile)
    pruned = trk.sync_from_datasets(datasets_dir=ds_dir, path=tfile, prune_missing=True, clear_missing_transferred=False)
    assert "05" not in pruned.get("2017", {})
    assert pruned["2017"]["12"]["single_transferred"] is True

    s_file.unlink()
    exact = trk.sync_from_datasets(datasets_dir=ds_dir, path=tfile, prune_missing=True, clear_missing_transferred=True)
    assert exact == {}


def test_remote_drive_precheck_skips_cds_download_and_sequential_deletes(tmp_path, monkeypatch):
    datasets_dir = tmp_path / "datasets"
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

    fake_sess = _FakeDriveSession(valid_token="tok-1")
    # Simulate a wiped Colab VM where single-level GRIB is already in Google Drive (not tracked locally)
    fake_sess.folders[("root", "AIWP_data")] = "f-aiwp"
    fake_sess.folders[("f-aiwp", "datasets")] = "f-ds"
    fake_sess.folders[("f-ds", "single_levels")] = "f-sl"
    fake_sess.folders[("f-sl", "2017")] = "f-sl-17"
    fake_sess.files[("f-sl-17", "era5_single_2017_01.grib")] = {
        "id": "existing-single",
        "name": "era5_single_2017_01.grib",
        "size": "1234",
    }

    submitted_datasets: list[str] = []

    class _FakeRemote:
        def __init__(self, req_id: str):
            self.request_id = req_id
            self.status = "accepted"

        def download(self, target: str) -> str:
            Path(target).write_bytes(b"PRESSURE_DATA")
            return target

    class _FakeCDSClient:
        def __init__(self, wait_until_complete=True, quiet=False):
            self.client = types.SimpleNamespace(get_remote=lambda rid: (_ for _ in ()).throw(KeyError(rid)))

        def retrieve(self, dataset: str, request: dict):
            submitted_datasets.append(dataset)
            return _FakeRemote("job-p")

    monkeypatch.setitem(sys.modules, "cdsapi", types.SimpleNamespace(Client=_FakeCDSClient))

    uploader = ttd.GoogleDriveUploader(
        token="tok-1",
        drive_folder="AIWP_data/datasets",
        chunk_bytes=256 * 1024,
        session=fake_sess,
    )
    ok = ttd.run_download_and_transfer(
        years=[2017],
        months=["01"],
        profile="pangu",
        datasets_dir=datasets_dir,
        uploader=uploader,
        download_workers=1,
        upload_workers=1,
        delete_after_upload=True,
        sequential=True,
        non_interactive=True,
    )
    assert ok
    assert submitted_datasets == ["reanalysis-era5-pressure-levels"]
    assert not (datasets_dir / "pressure_levels" / "2017" / "era5_pressure_2017_01.grib").exists()
    assert trk.get_tracking_status(2017, "01", "single", path=tfile) == (False, True)
    assert trk.get_tracking_status(2017, "01", "pressure", path=tfile) == (True, True)
