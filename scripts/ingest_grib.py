from pathlib import Path
import numpy as np
import xarray as xr

REPO_ROOT = Path(__file__).resolve().parent.parent
GRIB_PATH = REPO_ROOT / "data" / "acb7bd6ab1dbb9c62654059fb2651c10.grib"
OUT_DIR = REPO_ROOT / "outputs"
OUT_DIR.mkdir(exist_ok=True)

NC_OUT = OUT_DIR / "era5_india_ingested.nc"
REPORT_OUT = OUT_DIR / "ingest_report.txt"


def main() -> None:
    if not GRIB_PATH.exists():
        gribs = list(REPO_ROOT.glob("*.grib*")) + list((REPO_ROOT / "data").glob("*.grib*"))
        raise FileNotFoundError(f"GRIB not found at {GRIB_PATH}. Found: {gribs}")

    ds = xr.open_dataset(GRIB_PATH, engine="cfgrib")

    dim_time = "time" if "time" in ds.sizes else "valid_time"
    t_vals = ds["valid_time"].values if "valid_time" in ds.coords else ds[dim_time].values

    lat_name = "latitude" if "latitude" in ds.coords else "lat"
    lon_name = "longitude" if "longitude" in ds.coords else "lon"

    diffs_hours = np.diff(t_vals).astype("timedelta64[h]").astype(int)
    unique_diffs, counts = np.unique(diffs_hours, return_counts=True)

    lines = [
        "=== INGEST AUDIT ===",
        f"Source: {GRIB_PATH}",
        f"Sizes: {dict(ds.sizes)}",
        f"Variables: {list(ds.data_vars)}",
        f"Time ({dim_time}): {str(t_vals[0])} --> {str(t_vals[-1])} (n={len(t_vals)})",
        f"Time step gaps (hours -> count): {dict(zip(unique_diffs.tolist(), counts.tolist()))}",
        f"Duplicate timestamps: {int(len(t_vals) - len(np.unique(t_vals)))}",
        f"Lat: {float(ds[lat_name].min()):.2f} to {float(ds[lat_name].max()):.2f} (n={len(ds[lat_name])})",
        f"Lon: {float(ds[lon_name].min()):.2f} to {float(ds[lon_name].max()):.2f} (n={len(ds[lon_name])})",
        "",
        "=== FIRST TIMESTEP CHECK ===",
    ]

    for name, da in ds.data_vars.items():
        first = da.isel({dim_time: 0}).values
        lines.append(
            f"{name}: min={float(np.nanmin(first)):.2f}, "
            f"max={float(np.nanmax(first)):.2f}, "
            f"nan_frac={float(np.isnan(first).mean()):.4f}, "
            f"inf={int(np.isinf(first).sum())}"
        )

    # Standardize coordinate names and ascending latitude for downstream scripts
    rename_map = {}
    if lat_name != "lat":
        rename_map[lat_name] = "lat"
    if lon_name != "lon":
        rename_map[lon_name] = "lon"
    ds_clean = ds.rename(rename_map)

    if "lat" in ds_clean.coords and ds_clean.lat.values[0] > ds_clean.lat.values[-1]:
        ds_clean = ds_clean.sortby("lat")

    # Drop extra GRIB metadata coords that sometimes break NetCDF encoding
    for extra in ("step", "surface", "valid_time"):
        if extra in ds_clean.coords and extra not in ds_clean.dims:
            ds_clean = ds_clean.drop_vars(extra)

    encoding = {var: {"zlib": True, "complevel": 4} for var in ds_clean.data_vars}
    ds_clean.to_netcdf(NC_OUT, encoding=encoding)

    lines.append("")
    lines.append(f"Saved NetCDF: {NC_OUT}")
    report_text = "\n".join(lines)
    REPORT_OUT.write_text(report_text, encoding="utf-8")
    print(report_text)


if __name__ == "__main__":
    main()