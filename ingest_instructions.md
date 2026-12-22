# ERA5 Ingestion Instructions (2017–2026)

## Overview

[`scripts/ingest_era5.py`](scripts/ingest_era5.py) downloads hourly ERA5 reanalysis data in one-year outer chunks for 2017–2026. With its default `split_pressure_by_month=True`, it writes:

- Single levels: `datasets/single_levels/era5_single_<YEAR>.grib`
- Pressure levels: `datasets/pressure_levels/<YEAR>/era5_pressure_<YEAR>_<MM>.grib`

The output directory is `datasets/` at the repository root. Monthly pressure files help keep requests manageable while the outer loop remains year-by-year.

## Prerequisites

1. A Python environment with `cdsapi` and `pytest` installed. Install the project requirements and add these packages if they are not already available:

   ```bash
   python -m pip install -r requirements.txt
   python -m pip install cdsapi pytest
   ```

2. Copernicus Climate Data Store (CDS) account and API credentials configured as `~/.cdsapirc` on the machine that runs the job (or valid `CDSAPI_URL` / `CDSAPI_KEY` environment variables supported by your installed `cdsapi` version).
3. Accepted dataset terms/licenses on the CDS portal for:
   - `reanalysis-era5-single-levels`
   - `reanalysis-era5-pressure-levels`
4. Sufficient HPC scratch/project storage for multi-year global hourly GRIB files. These files can be very large; check your site's quota and preferred storage location first.

## Configure CDS credentials on HPC

Credentials are per-user and must be set up on the HPC account that submits/runs the job. Do not put the token in a batch script, source control, or a command-line argument that may be saved in shell history.

1. Sign in to the Copernicus CDS website, open your account/API key page, and copy the current API configuration shown there. CDS may use a personal access token and the endpoint can change; use the exact current values and format displayed by CDS rather than an old example copied from elsewhere.
2. SSH to the cluster and create/edit the config in your HPC home directory with a text editor:

   ```bash
   nano ~/.cdsapirc
   ```

   Paste the URL and key/token lines exactly as provided by CDS, save, and exit. Do not include shell quotes unless CDS explicitly shows them.
3. Restrict access to the file:

   ```bash
   chmod 600 ~/.cdsapirc
   ```

4. Verify that it is only readable by your account without printing the secret:

   ```bash
   ls -l ~/.cdsapirc
   ```

   The expected permissions are `-rw-------`. If your cluster requires credentials to be injected as environment variables, use its approved secret-management facility and set `CDSAPI_URL` and `CDSAPI_KEY` in the job environment without writing the secret into the script or logs.
5. On the CDS portal, ensure you have accepted the terms for both ERA5 datasets listed above. Some HPC systems require outbound HTTPS access to CDS; contact your cluster administrators if requests cannot reach the service.

## Running tests (local / pre-HPC check)

Run from the repository root. Unit and dry-run tests do not need network access or CDS credentials:

```bash
pytest -q -m "not live"
```

Optional live smoke test (small India-region bounding box, one day, requires working CDS credentials and accepted dataset terms):

```bash
pytest -q -m live
```

> **Air-gapped / Offline HPC:** If your HPC cluster has no outbound internet access, see [download_specs.md](download_specs.md) and run `python scripts/download_all_offline.py` on an internet-connected machine first, then transfer the populated repository to the HPC.

## Running on HPC

Do **not** run the full 2017–2026 ingestion on a login node. Submit it as a batch job (for example, Slurm). From the repository root, create a job script such as `era5_ingest.slurm`:

```bash
#!/bin/bash
#SBATCH --job-name=era5_ingest
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --output=logs/era5_ingest_%j.out
#SBATCH --error=logs/era5_ingest_%j.err

mkdir -p logs
python scripts/ingest_era5.py
```

Submit it with your site's scheduler command, commonly `sbatch era5_ingest.slurm`. Adjust time, memory, account/partition, and storage paths to match local HPC policy. Ensure the job uses the Python environment where `cdsapi` is installed and can read your `~/.cdsapirc`.

## Resume and operational notes

- **Idempotent resume:** Existing non-empty `.grib` files are skipped automatically.
- **Atomic writes:** Downloads go to `.grib.part` and are renamed to `.grib` only after completion. If a job is interrupted, inspect/remove stale `.part` files before rerunning; completed `.grib` files are preserved.
- **Batching:** If queue limits or walltimes are tight, invoke `ingest_era5_yearly(start_year, end_year)` in smaller year ranges from a Python entry point, or adjust the script's `__main__` call to the desired range.
- **Late-2026 coverage:** Recent 2026 months may lag final ERA5 reanalysis availability or be partial.
- **Post-ingestion merging:** Keep raw GRIBs as an immutable archive. Merge/convert into Zarr (appending along `time`) during GraphCast dataset preparation rather than concatenating GRIB files directly.

## Optional GRIB verification

After downloading a file, use `xarray` with the `cfgrib` engine to open it and inspect variables, pressure levels (for pressure-level files), and timestamps. The repository's existing GRIB audit workflow is documented in [README.md](README.md).
