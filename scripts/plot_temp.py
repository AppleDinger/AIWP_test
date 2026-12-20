from pathlib import Path
import matplotlib.pyplot as plt
import xarray as xr

REPO_ROOT = Path(__file__).resolve().parent.parent
NC_PATH = REPO_ROOT / "outputs" / "era5_india_ingested.nc"
OUT_PNG = REPO_ROOT / "outputs" / "temp_2m.png"


def main() -> None:
    if not NC_PATH.exists():
        raise FileNotFoundError(f"Run ingest_grib.py first. Missing: {NC_PATH}")

    ds = xr.open_dataset(NC_PATH)
    var_name = "t2m" if "t2m" in ds.data_vars else list(ds.data_vars)[0]
    time_dim = "time" if "time" in ds.sizes else "valid_time"

    da = ds[var_name].isel({time_dim: 0})
    ts = str(da.coords[time_dim].values)[:16] if time_dim in da.coords else "step 0"

    # Convert Kelvin -> Celsius for quick human sanity check (keep raw data untouched)
    data_c = da - 273.15

    plt.figure(figsize=(7, 5))
    im = data_c.plot(cmap="coolwarm")
    im.colorbar.set_label("2m Temperature (°C)")
    plt.title(f"ERA5 2m Temperature @ {ts} UTC")
    plt.xlabel("Longitude (°E)")
    plt.ylabel("Latitude (°N)")
    plt.tight_layout()
    plt.savefig(OUT_PNG, dpi=150)
    plt.close()
    print(f"Saved {OUT_PNG}")


if __name__ == "__main__":
    main()