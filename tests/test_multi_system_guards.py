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

