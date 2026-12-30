"""Unit tests for multi-system version-skew guards, Windows CSV fallback, and dataset-first independence."""

from __future__ import annotations

import builtins
import csv
from pathlib import Path
import sys

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from common.env_checks import EnvCheckReport, check_python_version, _parse_version_tuple
from common.metrics_io import CSV_FIELDNAMES, write_csv_with_fallback
from linux_hpc.run_model import _normalize_model_choice


def test_python_version_skew_flags_313_and_314_for_gpu():
    rep13 = EnvCheckReport()
    check_python_version(rep13, mode="linux_gpu_build", target_python="3.13")
    assert not rep13.ok
    assert any("3.13/3.14+" in e for e in rep13.errors)

    rep14 = EnvCheckReport()
    check_python_version(rep14, mode="linux_gpu_run", target_python="3.14")
    assert not rep14.ok

    rep11 = EnvCheckReport()
    check_python_version(rep11, mode="linux_gpu_build", target_python="3.11")
    assert rep11.ok

    rep_ds = EnvCheckReport()
    check_python_version(rep_ds, mode="datasets", target_python="3.13")
    assert rep_ds.ok


def test_version_tuple_parser_for_xarray_pin():
    assert _parse_version_tuple("2025.12.0") <= (2026, 2, 0)
    assert _parse_version_tuple("2026.2.0") <= (2026, 2, 0)
    assert _parse_version_tuple("2026.3.1") > (2026, 2, 0)


def test_windows_csv_permission_error_fallback(tmp_path, monkeypatch):
    target = tmp_path / "metrics.csv"
    real_open = Path.open

    def fake_open(self, mode="r", *args, **kwargs):
        if self == target and "w" in mode:
            raise PermissionError("Simulated Excel file lock on Windows")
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


def test_gc_topmodel_alias():
    model, alias = _normalize_model_choice("gc_topmodel")
    assert model == "graphcast"
    assert alias == "gc_topmodel"
    assert _normalize_model_choice("graphcast") == ("graphcast", None)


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


def test_hpc_offline_verify_bundle_detects_ready_bundle(tmp_path):
    from common.download_common import FALLBACK_MODELS, GCS_STATS_AND_SAMPLE
    from hpc_offline.verify_offline_bundle import verify_bundle

    (tmp_path / "python_portable.tar.gz").write_bytes(b"tar")
    wdir = tmp_path / "wheelhouse"
    wdir.mkdir()
    for name in ("pip-24.0.whl", "xarray-2025.1.whl", "cfgrib-0.9.whl", "eccodes-1.6.whl", "jax-0.4.whl", "torch-2.2.whl", "earth2studio-0.4.whl"):
        (wdir / name).write_bytes(b"whl")

    gc_dir = tmp_path / "outputs" / "gc_cache"
    gc_dir.mkdir(parents=True)
    (gc_dir / Path(FALLBACK_MODELS[0]).name).write_bytes(b"npz")
    for s in GCS_STATS_AND_SAMPLE:
        (gc_dir / Path(s).name).write_bytes(b"nc")

    assert verify_bundle(root_dir=tmp_path, cache_root=tmp_path / "outputs", wheel_dir=wdir, datasets_dir=tmp_path / "datasets")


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

    # Mark 2017-01 single as transferred (and NOT on disk in tmp_path/datasets)
    trk.mark_downloaded(2017, "01", "single", path=tfile)
    trk.mark_transferred(2017, "01", "single", path=tfile)
    ds_dir = tmp_path / "datasets"

    # Interactive TTY simulation: user confirms skip ('True') -> only pressure task remains
    monkeypatch.setattr(scy.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(scy, "prompt_confirm", lambda *a, **kw: True)
    tasks_skip = scy.collect_tasks_with_tracking(
        ds_dir, years=[2017], months=["01"], profile="pangu", non_interactive=False
    )
    assert [t[3] for t in tasks_skip] == [(2017, "pressure", "01")]

    # User answers 'n' (lost datasets -> re-download) -> both single & pressure are queued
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
    # Phase 1 submitted ALL jobs before ANY download ran
    assert events == [("submit", "2017_01_single"), ("submit", "2017_01_pressure")]
    saved_pending = scy._load_pending_jobs(pending_file)
    assert len(saved_pending) == 2

    # Phase 2 downloads and clears pending jobs
    for task, remote in submitted:
        scy._download_submitted_task(task, remote, pending_path=pending_file)
    assert len(events) == 4
    assert events[2][0] == "download" and events[3][0] == "download"
    assert scy._load_pending_jobs(pending_file) == {}
    assert (tmp_path / "s1.grib").exists() and (tmp_path / "p1.grib").exists()

