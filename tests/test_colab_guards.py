"""Unit tests for Colab guards, dependency filtering, CSV fallback, and dataset-first independence."""

from __future__ import annotations

import builtins
import csv
from pathlib import Path
import sys

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from colab.download_weights import select_graphcast_models, verify_graphcast_assets
from colab.run_model import _make_run_dir, _normalize_model_choice
from colab.setup_colab import filter_specs_for_profile
from common.download_common import FALLBACK_MODELS, GCS_STATS_AND_SAMPLE, ensure_cds_credentials
from common.env_checks import EnvCheckReport, check_python_version, is_colab, run_env_checks, _parse_version_tuple
from common.metrics_io import CSV_FIELDNAMES, write_csv_with_fallback


def test_python_version_skew_flags_313_and_314():
    rep13 = EnvCheckReport()
    check_python_version(rep13, mode="linux_gpu_run", target_python="3.13")
    assert not rep13.ok
    assert any("3.13/3.14+" in e for e in rep13.errors)

    rep14 = EnvCheckReport()
    check_python_version(rep14, mode="linux_gpu_run", target_python="3.14")
    assert not rep14.ok

    rep_colab_313 = EnvCheckReport()
    check_python_version(rep_colab_313, mode="colab", target_python="3.13")
    assert rep_colab_313.ok
    assert any("3.13/3.14+" in w for w in rep_colab_313.warnings)

    rep11 = EnvCheckReport()
    check_python_version(rep11, mode="colab", target_python="3.11")
    assert rep11.ok
    assert not rep11.warnings

    rep_ds = EnvCheckReport()
    check_python_version(rep_ds, mode="datasets", target_python="3.13")
    assert rep_ds.ok


def test_colab_detection_and_no_venv_warning(monkeypatch):
    monkeypatch.delenv("COLAB_RELEASE_TAG", raising=False)
    monkeypatch.delenv("COLAB_GPU", raising=False)
    monkeypatch.delenv("COLAB_BACKEND_VERSION", raising=False)
    monkeypatch.setenv("COLAB_RELEASE_TAG", "release-test")
    assert is_colab()

    rep = run_env_checks(mode="colab", require_venv=True)
    assert not any("No .venv active" in w for w in rep.warnings)


def test_version_tuple_parser_for_xarray_pin():
    assert _parse_version_tuple("2025.12.0") <= (2026, 2, 0)
    assert _parse_version_tuple("2026.2.0") <= (2026, 2, 0)
    assert _parse_version_tuple("2026.3.1") > (2026, 2, 0)


def test_filter_specs_for_colab_profiles():
    req = ROOT_DIR / "requirements-colab.txt"
    ds_specs = filter_specs_for_profile(req, "datasets")
    assert ds_specs == ["cdsapi>=0.7.0"]

    gc_specs = filter_specs_for_profile(req, "graphcast")
    assert any(s.startswith("graphcast") for s in gc_specs)
    assert not any("earth2studio" in s for s in gc_specs)

    fcn_specs = filter_specs_for_profile(req, "fourcastnet")
    assert "earth2studio[fcn]>=0.4.0" in fcn_specs
    assert not any(s.startswith("graphcast") for s in fcn_specs)

    pangu_specs = filter_specs_for_profile(req, "pangu")
    assert "earth2studio[pangu]>=0.4.0" in pangu_specs

    all_specs = filter_specs_for_profile(req, "all")
    assert any("earth2studio[fcn,pangu]" in s for s in all_specs)
    assert any(s.startswith("graphcast") for s in all_specs)


def test_colab_download_weights_selection_and_verify(tmp_path):
    assert select_graphcast_models(None, "small", non_interactive=True) == [FALLBACK_MODELS[0]]
    assert select_graphcast_models(None, "gc_topmodel", non_interactive=True) == [FALLBACK_MODELS[2]]
    assert len(select_graphcast_models(None, "all", non_interactive=True)) == len(FALLBACK_MODELS)

    gc_dir = tmp_path / "gc_cache"
    gc_dir.mkdir(parents=True)
    selected = [FALLBACK_MODELS[0]]
    assert not verify_graphcast_assets(gc_dir, selected)

    (gc_dir / Path(FALLBACK_MODELS[0]).name).write_bytes(b"npz")
    for s in GCS_STATS_AND_SAMPLE:
        (gc_dir / Path(s).name).write_bytes(b"nc")
    assert verify_graphcast_assets(gc_dir, selected)


def test_colab_run_dir_and_gc_topmodel_alias(tmp_path):
    model, alias = _normalize_model_choice("gc_topmodel")
    assert model == "graphcast"
    assert alias == "gc_topmodel"
    assert _normalize_model_choice("graphcast") == ("graphcast", None)

    out_dir = _make_run_dir(tmp_path, "graphcast", "010124-210124", "operational", 10, 10, "00")
    assert out_dir == tmp_path / "graphcast" / "010124_210124_operational_h00_d10_s10"


def test_windows_csv_permission_error_fallback(tmp_path, monkeypatch):
    target = tmp_path / "metrics.csv"
    real_open = Path.open

    def fake_open(self, mode="r", *args, **kwargs):
        if self == target and "w" in mode:
            raise PermissionError("Simulated lock")
        return real_open(self, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", fake_open)
    row = {k: "0" for k in CSV_FIELDNAMES}
    written_path = write_csv_with_fallback(target, CSV_FIELDNAMES, [row])
    assert written_path != target
    assert written_path.name.startswith("metrics_")
    assert written_path.suffix == ".csv"
    assert written_path.exists()
    with written_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1


def test_dataset_downloader_imports_without_ml_packages(monkeypatch):
    """Ensure submit_cds_year and download_common can run right after git clone without ML/GRIB deps."""
    blocked = {"numpy", "xarray", "jax", "torch", "eccodes", "cfgrib", "matplotlib"}
    orig_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name.split(".")[0] in blocked:
            raise ImportError(f"Blocked heavy import: {name}")
        return orig_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    sys.modules.pop("common.download_common", None)
    sys.modules.pop("common.submit_cds_year", None)
    import common.submit_cds_year  # noqa: F401


def test_pangu_onnx_recursive_resolution(tmp_path):
    from common.backends.pangu_backend import _resolve_pangu_onnx

    nested = tmp_path / "pangu_cache" / "earth2studio_hash"
    nested.mkdir(parents=True)
    target = nested / "pangu_weather_24.onnx"
    target.write_bytes(b"onnx-bytes")
    assert _resolve_pangu_onnx(tmp_path / "pangu_cache", "pangu_weather_24.onnx") == target


def test_cds_credentials_ignore_cached_files_and_do_not_persist(tmp_path, monkeypatch):
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("USERPROFILE", str(fake_home))
    monkeypatch.delenv("CDSAPI_KEY", raising=False)
    monkeypatch.delenv("CDSAPI_URL", raising=False)

    # Even if ~/.cdsapirc exists on disk, ensure_cds_credentials must not reuse it
    (fake_home / ".cdsapirc").write_text(
        "url: https://cds.climate.copernicus.eu/api\nkey: 11111111-1111-1111-1111-111111111111\n",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="Missing CDSAPI_KEY"):
        ensure_cds_credentials(non_interactive=True)

    # Explicit key sets os.environ in-memory without writing ~/.cdsapirc
    ensure_cds_credentials(cds_key="00000000-0000-0000-0000-000000000000", non_interactive=True)
    import os
    assert os.environ["CDSAPI_KEY"] == "00000000-0000-0000-0000-000000000000"


def test_tracking_confirmation_skips_or_redownloads(tmp_path, monkeypatch):
    import common.submit_cds_year as scy
    import common.track_era5 as trk

    tfile = tmp_path / "era5_tracking.json"
    monkeypatch.setattr(trk, "TRACKING_FILE", tfile)
    monkeypatch.setattr(
        scy,
        "get_tracking_status",
        lambda y, m, k: trk.get_tracking_status(y, m, k, path=tfile),
    )
    monkeypatch.setattr(scy, "sync_from_datasets", lambda d: {})

    trk.mark_downloaded(2017, "01", "single", path=tfile)
    trk.mark_transferred(2017, "01", "single", path=tfile)
    ds_dir = tmp_path / "datasets"

    monkeypatch.setattr(scy.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(scy, "prompt_confirm", lambda *a, **kw: True)
    tasks_skip = scy.collect_tasks_with_tracking(
        ds_dir, years=[2017], months=["01"], profile="pangu", non_interactive=False
    )
    assert [t[3] for t in tasks_skip] == [(2017, "pressure", "01")]

    monkeypatch.setattr(scy, "prompt_confirm", lambda *a, **kw: False)
    tasks_redl = scy.collect_tasks_with_tracking(
        ds_dir, years=[2017], months=["01"], profile="pangu", non_interactive=False
    )
    assert {t[3] for t in tasks_redl} == {(2017, "single", "01"), (2017, "pressure", "01")}


def test_two_phase_submit_all_then_download(tmp_path, monkeypatch):
    import types
    import common.submit_cds_year as scy
    import common.track_era5 as trk

    events: list[tuple[str, str]] = []
    pending_file = tmp_path / "era5_pending_jobs.json"
    tfile = tmp_path / "era5_tracking.json"

    class FakeRemote:
        def __init__(self, req_id: str, dest_name: str):
            self.request_id = req_id
            self.status = "accepted"
            self._dest_name = dest_name

        def download(self, target: str) -> str:
            events.append(("download", self._dest_name))
            Path(target).write_bytes(b"GRIB")
            return target

    class FakeInnerClient:
        def get_remote(self, req_id: str):
            raise KeyError(req_id)

    class FakeCDSClient:
        def __init__(self, wait_until_complete=True, quiet=False):
            self.wait_until_complete = wait_until_complete
            self.client = FakeInnerClient()
            self._counter = 0

        def retrieve(self, dataset: str, request: dict):
            self._counter += 1
            dest_tag = f"{request['year'][0]}_{request['month'][0]}_{dataset.split('-')[-2]}"
            events.append(("submit", dest_tag))
            return FakeRemote(f"job-{self._counter}", dest_tag)

    monkeypatch.setitem(sys.modules, "cdsapi", types.SimpleNamespace(Client=FakeCDSClient))
    monkeypatch.setattr(scy, "PENDING_JOBS_FILE", pending_file)
    monkeypatch.setattr(scy, "mark_downloaded", lambda y, m, k: trk.mark_downloaded(y, m, k, path=tfile))

    tasks = [
        ("reanalysis-era5-single-levels", {"year": ["2017"], "month": ["01"]}, tmp_path / "s1.grib", (2017, "single", "01")),
        ("reanalysis-era5-pressure-levels", {"year": ["2017"], "month": ["01"]}, tmp_path / "p1.grib", (2017, "pressure", "01")),
    ]

    submitted = scy._submit_all_upfront(tasks, pending_path=pending_file, pace_seconds=0.0)
    assert events == [("submit", "2017_01_single"), ("submit", "2017_01_pressure")]
    saved_pending = scy._load_pending_jobs(pending_file)
    assert len(saved_pending) == 2

    for task, remote in submitted:
        scy._download_submitted_task(task, remote, pending_path=pending_file)
    assert len(events) == 4
    assert events[2][0] == "download" and events[3][0] == "download"
    assert scy._load_pending_jobs(pending_file) == {}
    assert (tmp_path / "s1.grib").exists() and (tmp_path / "p1.grib").exists()


def test_download_cds_grib_wait_and_byte_progress(tmp_path, capsys, monkeypatch):
    import time as time_mod
    from common.download_common import download_cds_grib

    real_sleep = time_mod.sleep
    monkeypatch.setattr(time_mod, "sleep", lambda *_: None)

    class _FakeResults:
        content_length = 2 * 1024 * 1024

        def download(self, target: str) -> str:
            Path(target).write_bytes(b"X" * (1024 * 1024))
            real_sleep(0.06)
            Path(target).write_bytes(b"X" * self.content_length)
            return target

    class _FakeProgressRemote:
        def __init__(self):
            self._polls = 0
            self.last_status = "accepted"

        @property
        def results_ready(self) -> bool:
            self._polls += 1
            if self._polls == 1:
                self.last_status = "accepted"
                return False
            self.last_status = "successful"
            return True

        def get_results(self):
            return _FakeResults()

    dest = tmp_path / "era5_single_2017_12.grib"
    ok = download_cds_grib(None, "reanalysis-era5-single-levels", {}, dest, remote=_FakeProgressRemote(), progress_interval=0.02)
    assert ok
    assert dest.stat().st_size == 2 * 1024 * 1024
    out = capsys.readouterr().out
    assert "[stage:accepted] era5_single_2017_12.grib | CDS status=accepted" in out
    assert "[stage:accepted] era5_single_2017_12.grib | 2.0 MB ready on CDS" in out
    assert "[downloading] era5_single_2017_12.grib |" in out
    assert "MB/s | ETA " in out
    assert "[stage:downloaded] era5_single_2017_12.grib | 100.0%" in out


def test_download_cds_grib_retries_transient_error(tmp_path, capsys, monkeypatch):
    import time as time_mod
    from common.download_common import download_cds_grib

    monkeypatch.setattr(time_mod, "sleep", lambda *_: None)
    attempts = {"count": 0}

    class _FlakyResults:
        content_length = 4

        def download(self, target: str) -> str:
            attempts["count"] += 1
            if attempts["count"] == 1:
                raise TimeoutError("transient CDS socket read timeout")
            Path(target).write_bytes(b"GRIB")
            return target

    class _FakeRemote:
        results_ready = True
        last_status = "successful"

        def get_results(self):
            return _FlakyResults()

    dest = tmp_path / "era5_pressure_2017_12.grib"
    ok = download_cds_grib(None, "reanalysis-era5-pressure-levels", {}, dest, remote=_FakeRemote(), progress_interval=1.0)
    assert ok
    assert attempts["count"] == 2
    assert dest.read_bytes() == b"GRIB"
    assert "[retry] era5_pressure_2017_12.grib | transient download error" in capsys.readouterr().out


def test_gui_prompts_headless_guard_and_transfer_gui_wiring(monkeypatch, tmp_path):
    import types
    from common.gui_prompts import FormField, GuiUnavailableError, can_use_gui, prompt_gui_form
    import common.transfer_to_drive as ttd

    monkeypatch.setenv("AIWP_NO_GUI", "1")
    assert can_use_gui(force_gui=True) is False
    monkeypatch.delenv("AIWP_NO_GUI", raising=False)
    assert can_use_gui(force_gui=False, no_gui=True) is False

    # Even if tkinter import fails, prompt_gui_form raises GuiUnavailableError cleanly
    monkeypatch.setitem(sys.modules, "tkinter", None)
    with pytest.raises(GuiUnavailableError):
        prompt_gui_form("Test", [FormField("x", "X", "entry", default="1")])

    # Mock GUI returning selections into transfer_to_drive.main() dry-run
    datasets_dir = tmp_path / "datasets"
    datasets_dir.mkdir()
    captured = {}

    def _fake_gui_form(**kwargs):
        captured["title"] = kwargs["title"]
        captured["links"] = [b.label for b in (kwargs.get("links") or [])]
        return {
            "years": "2017",
            "months": "12",
            "profile": "pangu",
            "datasets_dir": str(datasets_dir),
            "cds_key": "",
            "drive_token": "",
            "drive_folder": "AIWP_data/datasets",
            "sequential": True,
            "delete_after_upload": False,
        }

    called = {}
    monkeypatch.setattr(ttd, "can_use_gui", lambda force_gui=False, no_gui=False: True)
    monkeypatch.setattr(ttd, "prompt_gui_form", _fake_gui_form)
    monkeypatch.setattr(
        ttd,
        "run_download_and_transfer",
        lambda **kw: called.update(kw) or True,
    )
    monkeypatch.setattr(ttd, "ensure_cdsapi", lambda: None)
    monkeypatch.setattr(ttd, "ensure_cds_credentials", lambda **kw: None)
    monkeypatch.setattr(
        ttd,
        "resolve_drive_uploader",
        lambda args: types.SimpleNamespace(verify_auth=lambda: {}),
    )
    monkeypatch.setattr(sys, "argv", ["transfer_to_drive.py", "--gui"])
    rc = ttd.main()
    assert rc == 0
    assert called["years"] == [2017]
    assert called["months"] == ["12"]
    assert called["profile"] == "pangu"
    assert called["sequential"] is True
    assert len(captured["links"]) == 2
