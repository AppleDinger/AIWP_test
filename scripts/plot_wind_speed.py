from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

REPO_ROOT = Path(__file__).resolve().parent.parent
NC_PATH = REPO_ROOT / "outputs" / "era5_india_ingested.nc"
OUT_PNG = REPO_ROOT / "outputs" / "wind_speed_100m.png"


def main() -> None:
    if not NC_PATH.exists():
        raise FileNotFoundError(f"Run ingest_grib.py first. Missing: {NC_PATH}")

    ds = xr.open_dataset(NC_PATH)
    if not {"u100", "v100"}.issubset(ds.data_vars):
        raise KeyError(f"Need u100 and v100 in {NC_PATH}. Found: {list(ds.data_vars)}")

    time_dim = "time" if "time" in ds.sizes else "valid_time"
    u = ds["u100"].isel({time_dim: 0})
    v = ds["v100"].isel({time_dim: 0})
    ws = np.hypot(u, v)
    ts = str(u.coords[time_dim].values)[:16] if time_dim in u.coords else "step 0"

    plt.figure(figsize=(7, 5))
    im = ws.plot(cmap="viridis")
    im.colorbar.set_label("100m Wind Speed (m/s)")
    plt.title(f"ERA5 100m Wind Speed @ {ts} UTC")
    plt.xlabel("Longitude (°E)")
    plt.ylabel("Latitude (°N)")
    plt.tight_layout()
    plt.savefig(OUT_PNG, dpi=150)
    plt.close()
    print(f"Saved {OUT_PNG}")


if __name__ == "__main__":
    main()