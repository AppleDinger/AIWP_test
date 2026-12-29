"""Offline unit tests for the GRIB-to-canonical normalizer and superset support."""

from pathlib import Path
import sys

import numpy as np
import xarray as xr

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import common.grib_normalizer as bridge


def _make_synthetic_era5(
    include_all_levels: bool = True,
    pressure_step_hours: int = 1,
    single_step_hours: int = 1,
    use_37_levels: bool = False,
    include_fcn_extras: bool = False,
    use_valid_time_dim: bool = False,
):
    times_s = np.array(
        [np.datetime64("2024-01-01T00:00:00") + np.timedelta64(h, "h") for h in range(0, 48, single_step_hours)],
        dtype="datetime64[ns]",
    )
    times_p = np.array(
        [np.datetime64("2024-01-01T00:00:00") + np.timedelta64(h, "h") for h in range(0, 48, pressure_step_hours)],
        dtype="datetime64[ns]",
    )
    lat = np.linspace(90.0, -90.0, 19)
    lon = np.linspace(-180.0, 170.0, 36)
    t_dim = "valid_time" if use_valid_time_dim else "time"

    if use_37_levels:
        levels = list(bridge.EXPECTED_PRESSURE_LEVELS_37_HPA)
    elif include_all_levels:
        levels = list(bridge.EXPECTED_PRESSURE_LEVELS_HPA)
    else:
        levels = [500, 850, 1000]

    s_data = {
        "t2m": ((t_dim, "latitude", "longitude"), np.full((len(times_s), len(lat), len(lon)), 290.0)),
        "u10": ((t_dim, "latitude", "longitude"), np.ones((len(times_s), len(lat), len(lon)))),
        "v10": ((t_dim, "latitude", "longitude"), np.zeros((len(times_s), len(lat), len(lon)))),
        "msl": ((t_dim, "latitude", "longitude"), np.full((len(times_s), len(lat), len(lon)), 101325.0)),
        "tp": ((t_dim, "latitude", "longitude"), np.full((len(times_s), len(lat), len(lon)), 0.001)),
    }
    if include_fcn_extras:
        s_data["u100"] = ((t_dim, "latitude", "longitude"), np.full((len(times_s), len(lat), len(lon)), 2.0))
        s_data["v100"] = ((t_dim, "latitude", "longitude"), np.full((len(times_s), len(lat), len(lon)), 1.0))
        s_data["tcwv"] = ((t_dim, "latitude", "longitude"), np.full((len(times_s), len(lat), len(lon)), 20.0))
    ds_single = xr.Dataset(
        s_data,
        coords={t_dim: times_s, "latitude": lat, "longitude": lon},
    )

    p_shape = (len(times_p), len(levels), len(lat), len(lon))
    p_data = {
        var: ((t_dim, "isobaricInhPa", "latitude", "longitude"), np.ones(p_shape))
        for var in bridge.PRESSURE_VAR_MAP
    }
    if include_fcn_extras:
        p_data["r"] = ((t_dim, "isobaricInhPa", "latitude", "longitude"), np.full(p_shape, 50.0))
    ds_pressure = xr.Dataset(
        p_data,
        coords={t_dim: times_p, "isobaricInhPa": levels, "latitude": lat, "longitude": lon},
    )
    return ds_single, ds_pressure


def test_bridge_validates_and_computes_6h_tp():
    ds_s, ds_p = _make_synthetic_era5(include_all_levels=True)
    bridged, report = bridge.validate_and_bridge(
        ds_s,
        ds_p,
        init_time=np.datetime64("2024-01-01T12:00:00"),
    )
    assert report.ok, report.errors
    assert bridged is not None
    assert bridged["lat"].values[0] < bridged["lat"].values[-1]
    assert bridged["lon"].values[0] >= 0.0
    assert list(bridged["level"].values) == list(bridge.EXPECTED_PRESSURE_LEVELS_HPA)
    assert np.allclose(bridged["total_precipitation_6hr"].values, 0.006)
    assert bridged.sizes["time"] == 2
    assert bridged["2m_temperature"].dtype == np.float32


def test_bridge_handles_valid_time_dim():
    ds_s, ds_p = _make_synthetic_era5(include_all_levels=True, use_valid_time_dim=True)
    bridged, report = bridge.validate_and_bridge(
        ds_s,
        ds_p,
        init_time=np.datetime64("2024-01-01T18:00:00"),
        lead_steps=4,
    )
    assert report.ok, report.errors
    assert bridged is not None
    assert "time" in bridged.sizes
    assert bridged.sizes["time"] == 6


def test_bridge_6hourly_pressure_with_hourly_single():
    ds_s, ds_p = _make_synthetic_era5(include_all_levels=True, pressure_step_hours=6)
    bridged, report = bridge.validate_and_bridge(
        ds_s,
        ds_p,
        init_time=np.datetime64("2024-01-01T18:00:00"),
        lead_steps=4,
    )
    assert report.ok, report.errors
    assert bridged is not None
    assert bridged.sizes["time"] == 6
    assert np.allclose(bridged["total_precipitation_6hr"].values, 0.006)


def test_bridge_6hourly_single_and_pressure():
    ds_s, ds_p = _make_synthetic_era5(include_all_levels=True, pressure_step_hours=6, single_step_hours=6)
    bridged, report = bridge.validate_and_bridge(
        ds_s,
        ds_p,
        init_time=np.datetime64("2024-01-01T18:00:00"),
        lead_steps=4,
    )
    assert report.ok, report.errors
    assert bridged is not None
    assert bridged.sizes["time"] == 6
    assert any("Falling back to 1-step tp" in w for w in report.warnings)


def test_bridge_fails_on_missing_pressure_levels():
    ds_s, ds_p = _make_synthetic_era5(include_all_levels=False)
    bridged, report = bridge.validate_and_bridge(ds_s, ds_p)
    assert not report.ok
    assert bridged is None
    assert any("Pressure levels mismatch" in e for e in report.errors)


def test_bridge_37_levels_subset_and_optional_fcn_vars():
    ds_s, ds_p = _make_synthetic_era5(use_37_levels=True, pressure_step_hours=6, include_fcn_extras=True)
    bridged_13, report_13 = bridge.validate_and_bridge(
        ds_s,
        ds_p,
        init_time=np.datetime64("2024-01-01T18:00:00"),
        lead_steps=4,
        target_levels=bridge.EXPECTED_PRESSURE_LEVELS_HPA,
        include_optional_vars=True,
    )
    assert report_13.ok, report_13.errors
    assert bridged_13 is not None
    assert list(bridged_13["level"].values) == list(bridge.EXPECTED_PRESSURE_LEVELS_HPA)
    assert "relative_humidity" in bridged_13.data_vars
    assert "total_column_water_vapour" in bridged_13.data_vars
    assert "100m_u_component_of_wind" in bridged_13.data_vars
