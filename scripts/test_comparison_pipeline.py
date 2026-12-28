"""Offline unit tests for CLI parsers, CSV/manifest schema, Pangu import, and comparison gating."""

from __future__ import annotations

import csv
import datetime as dt
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import pytest
import xarray as xr

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from download_common import ensure_cds_credentials, parse_months_spec, parse_years_spec
from backends.era5_loader import build_init_schedule, parse_ddmmyy_range
from backends.metrics_io import (
    CANONICAL_VARS,
    build_forecast_dataset,
    compute_step_metrics,
    extract_canonical_fields,
    infer_domain_info,
    save_run_outputs,
)
from backends.pangu_importer import import_pangu_outputs
import compare_and_visualize as cmp_viz


def _synthetic_canonical(init_times, leads, seed_offset: float = 0.0, precip_supported: bool = True):
    lats = np.linspace(-90.0, 90.0, 7)
    lons = np.linspace(0.0, 330.0, 12)
    slices = []
    for i, t0 in enumerate(init_times):
        vtimes = np.array([np.datetime64(t0 + dt.timedelta(hours=h), "ns") for h in leads], dtype="datetime64[ns]")
        shape = (len(leads), len(lats), len(lons))
        data = {
            "temp_2m_C": (("time", "lat", "lon"), np.full(shape, 15.0 + seed_offset + i)),
            "msl_pressure_hPa": (("time", "lat", "lon"), np.full(shape, 1013.0 + seed_offset)),
            "geopotential_500hPa_m2s2": (("time", "lat", "lon"), np.full(shape, 54000.0 + seed_offset * 10)),
            "wind_10m_speed_ms": (("time", "lat", "lon"), np.full(shape, 5.0 + seed_offset)),
            "temp_850hPa_C": (("time", "lat", "lon"), np.full(shape, 5.0 + seed_offset)),
            "wind_850hPa_speed_ms": (("time", "lat", "lon"), np.full(shape, 8.0 + seed_offset)),
        }
        if precip_supported:
            data["precip_6h_mm"] = (("time", "lat", "lon"), np.full(shape, 0.5 + seed_offset * 0.1))
        ds = xr.Dataset(data, coords={"time": vtimes, "lat": lats, "lon": lons})
        slices.append(extract_canonical_fields(ds, precip_supported=precip_supported))
    return slices


def _write_dummy_run(out_root: Path, model: str, variant: str, range_str: str, inits, leads, offset: float):
    precip_supported = model == "graphcast"
    pred_slices = _synthetic_canonical(inits, leads, seed_offset=offset, precip_supported=precip_supported)
    truth_slices = _synthetic_canonical(inits, leads, seed_offset=0.0, precip_supported=True)
    domain_info = infer_domain_info(pred_slices[0])
    rows = []
    for t0, p_ds, t_ds in zip(inits, pred_slices, truth_slices):
        rows.extend(
            compute_step_metrics(
                p_ds, t_ds, model=model, variant=variant, init_dt=t0,
                lead_hours_list=leads, domain_info=domain_info, precip_supported=precip_supported,
            )
        )
    f_ds = build_forecast_dataset(inits, leads, pred_slices, precip_supported=precip_supported)
    run_dir = out_root / model / f"{range_str.replace('-', '_')}_{variant}"
    save_run_outputs(
        run_dir=run_dir,
        model=model,
        variant=variant,
        range_ddmmyy=range_str,
        stride_days=1,
        init_times=inits,
        lead_hours_list=leads,
        rows=rows,
        forecast_ds=f_ds,
        domain_info=domain_info,
        hyperparams={"seed": 0},
        precip_supported=precip_supported,
        last_pred=pred_slices[-1].isel(time=-1),
        last_truth=truth_slices[-1].isel(time=-1),
        last_label="test",
        skip_plots=True,
    )
    return run_dir


def test_years_months_and_ddmmyy_parsers():
    assert parse_years_spec("all") == list(range(2017, 2027))
    assert parse_years_spec("2018-2020,2024") == [2018, 2019, 2020, 2024]
    assert parse_months_spec("all") == [f"{m:02d}" for m in range(1, 13)]
    assert parse_months_spec("01-03,12") == ["01", "02", "03", "12"]

    s, e = parse_ddmmyy_range("010124-050124")
    inits = build_init_schedule(s, e, x_days=2, stride_days=1, init_hour="00")
    assert [t.strftime("%Y-%m-%d %H:%M") for t in inits] == [
        "2024-01-03 00:00",
        "2024-01-04 00:00",
        "2024-01-05 00:00",
    ]


def test_non_interactive_credentials_fail_fast(monkeypatch):
    monkeypatch.setenv("HOME", tempfile.gettempdir())
    monkeypatch.setenv("USERPROFILE", tempfile.gettempdir())
    monkeypatch.delenv("CDSAPI_KEY", raising=False)
    monkeypatch.delenv("CDSAPI_URL", raising=False)
    # Only fail when .env doesn't exist; pass invalid/empty key check with non_interactive=True
    ensure_cds_credentials(cds_key="00000000-0000-0000-0000-000000000000", non_interactive=True)
    assert os.environ["CDSAPI_URL"] == "https://cds.climate.copernicus.eu/api"
    assert os.environ["CDSAPI_KEY"] == "00000000-0000-0000-0000-000000000000"


def test_pangu_csv_uses_na_for_tp_and_nan_for_acc(tmp_path):
    inits = [dt.datetime(2024, 1, 2, 0, 0)]
    leads = [6, 12]
    rdir = _write_dummy_run(tmp_path, "pangu", "pangu24_6", "010124-020124", inits, leads, offset=0.2)
    with (rdir / "metrics.csv").open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    tp_rows = [r for r in rows if r["variable"] == "precip_6h_mm"]
    assert len(tp_rows) == 2
    assert all(r["pred_mean"] == "NA" and r["rmse"] == "NA" and r["truth_mean"] != "NA" for r in tp_rows)
    assert all(r["acc"] == "NaN" for r in rows)


def test_pangu_external_importer(tmp_path):
    inits = [dt.datetime(2024, 1, 3, 0, 0)]
    leads = [6, 12]
    lats = np.linspace(90.0, -90.0, 5)
    lons = np.linspace(-180.0, 150.0, 8)
    vtimes = np.array([np.datetime64(inits[0] + dt.timedelta(hours=h), "ns") for h in leads], dtype="datetime64[ns]")
    ext_ds = xr.Dataset(
        {
            "t2m": (("time", "latitude", "longitude"), np.full((2, 5, 8), 288.15)),
            "msl": (("time", "latitude", "longitude"), np.full((2, 5, 8), 101200.0)),
            "z500": (("time", "latitude", "longitude"), np.full((2, 5, 8), 54100.0)),
            "u10": (("time", "latitude", "longitude"), np.full((2, 5, 8), 3.0)),
            "v10": (("time", "latitude", "longitude"), np.full((2, 5, 8), 4.0)),
        },
        coords={"time": vtimes, "latitude": lats, "longitude": lons},
        attrs={"init_time": "2024-01-03T00:00:00"},
    )
    ext_nc = tmp_path / "friend_pangu.nc"
    ext_ds.to_netcdf(ext_nc)

    used_inits, used_leads, rows, f_ds, _, _, _, _ = import_pangu_outputs(
        ext_nc, variant="pangu24_6", datasets_dir=tmp_path / "no_era5"
    )
    assert used_inits == inits
    assert used_leads == leads
    assert "temp_2m_C" in f_ds.data_vars
    assert float(f_ds["temp_2m_C"].mean()) == pytest.approx(15.0)
    assert all(r["rmse"] == "NA" for r in rows)


def test_gating_suggests_max_overlap_and_runs_when_matched(tmp_path):
    leads = [6, 12]
    inits_full = [dt.datetime(2024, 1, 3, 0, 0), dt.datetime(2024, 1, 4, 0, 0), dt.datetime(2024, 1, 5, 0, 0)]
    inits_partial = [dt.datetime(2024, 1, 3, 0, 0), dt.datetime(2024, 1, 4, 0, 0)]

    _write_dummy_run(tmp_path, "graphcast", "operational", "020124-050124", inits_full, leads, offset=0.1)
    _write_dummy_run(tmp_path, "fourcastnet", "fcnv2_sm", "020124-050124", inits_full, leads, offset=0.3)
    _write_dummy_run(tmp_path, "pangu", "pangu24_6", "020124-040124", inits_partial, leads, offset=0.2)

    # Gate MUST fail on 020124-050124 (missing 2024-01-05 in pangu) and suggest max overlap (2 inits)
    ok, _, overlap = cmp_viz.verify_gate(tmp_path, ["graphcast", "fourcastnet", "pangu"], inits_full, leads)
    assert not ok
    assert overlap is not None
    assert overlap["init_times"] == ["2024-01-03T00:00:00", "2024-01-04T00:00:00"]
    assert overlap["lead_hours"] == [6, 12]

    # Gate passes on exact overlap (inits_partial) and produces comparison CSV, plots, and GIF animation
    rc = cmp_viz.run_comparison(
        out_root=tmp_path,
        models=["graphcast", "fourcastnet", "pangu"],
        range_str="020124-040124",
        x_days=1,
        stride_days=1,
        init_hour="00",
        anim_vars=["temp_2m_C"],
        anim_mode="rollout",
    )
    # Note: with range 020124-040124 and x_days=1, inits are [2024-01-03, 2024-01-04], leads=[6,12,18,24] -> test matching leads [6,12] via verify_gate
    assert rc == 1  # leads=[6,12,18,24] mismatches dummy leads=[6,12]

    # Now write matching 4-step runs and verify full comparison execution passes
    leads4 = [6, 12, 18, 24]
    _write_dummy_run(tmp_path, "graphcast", "operational", "020124-040124", inits_partial, leads4, offset=0.1)
    _write_dummy_run(tmp_path, "fourcastnet", "fcnv2_sm", "020124-040124", inits_partial, leads4, offset=0.3)
    _write_dummy_run(tmp_path, "pangu", "pangu24_6", "020124-040124", inits_partial, leads4, offset=0.2)

    rc_ok = cmp_viz.run_comparison(
        out_root=tmp_path,
        models=["graphcast", "fourcastnet", "pangu"],
        range_str="020124-040124",
        x_days=1,
        stride_days=1,
        init_hour="00",
        anim_vars=["temp_2m_C", "geopotential_500hPa_m2s2"],
        anim_mode="rollout",
    )
    assert rc_ok == 0
    comp_dir = tmp_path / "comparison" / "020124_040124_h00_d1_s1"
    assert (comp_dir / "comparison_metrics.csv").exists()
    assert (comp_dir / "comparison_metrics_wide.csv").exists()
    assert (comp_dir / "scorecard.png").exists()
    assert (comp_dir / "lead_rmse_mae_bias.png").exists()
    assert (comp_dir / "comparison_interactive.html").exists()
    assert list(comp_dir.glob("anim_temp_2m_C_rollout.*"))


def test_gating_no_overlap_reports_none(tmp_path):
    leads = [6, 12]
    _write_dummy_run(tmp_path, "graphcast", "operational", "010124-030124", [dt.datetime(2024, 1, 2, 0, 0)], leads, 0.1)
    _write_dummy_run(tmp_path, "fourcastnet", "fcnv2_sm", "050124-070124", [dt.datetime(2024, 1, 6, 0, 0)], leads, 0.2)
    _write_dummy_run(tmp_path, "pangu", "pangu24_6", "100124-120124", [dt.datetime(2024, 1, 11, 0, 0)], leads, 0.3)

    ok, _, overlap = cmp_viz.verify_gate(tmp_path, ["graphcast", "fourcastnet", "pangu"], [dt.datetime(2024, 1, 2, 0, 0)], leads)
    assert not ok
    assert overlap is None


def test_split_requirements_separates_vcs_from_pypi(tmp_path):
    from download_setup_bundle import split_requirements_file

    req = tmp_path / "req.txt"
    req.write_text(
        "# comment\n"
        "numpy>=1.26\n"
        "gdm-xarray-jax @ git+https://github.com/google-deepmind/xarray_jax.git@v0.1.1\n"
        "graphcast @ git+https://github.com/google-deepmind/graphcast.git\n",
        encoding="utf-8",
    )
    pypi, vcs = split_requirements_file(req)
    assert pypi == ["numpy>=1.26"]
    assert len(vcs) == 2
    assert all(u.startswith("git+https://") for u in vcs)
