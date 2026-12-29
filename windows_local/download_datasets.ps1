<#
.SYNOPSIS
Step 0 (Run First After Cloning): Install minimal `cdsapi` and download global ERA5 datasets.
Does NOT install jax, torch, graphcast, earth2studio, or GRIB libraries.
#>

param(
    [string]$Years = "all",
    [string]$Months = "all",
    [string]$Profile = "all",
    [switch]$DryRun,
    [switch]$NonInteractive
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoRoot

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Write-Host "[setup] Creating lightweight .venv for dataset downloads..." -ForegroundColor Cyan
    if (Get-Command py -ErrorAction SilentlyContinue) {
        try { py -3.11 -m venv .venv } catch { python -m venv .venv }
    } else {
        python -m venv .venv
    }
}

$VenvPy = Join-Path $RepoRoot ".venv\Scripts\python.exe"
Write-Host "[info] Using Python: $(& $VenvPy --version)" -ForegroundColor Cyan
Write-Host "[setup] Installing minimal dataset dependencies (requirements-datasets.txt)..." -ForegroundColor Cyan
& $VenvPy -m pip install -q -r requirements-datasets.txt

$ArgsList = @("common\submit_cds_year.py", "--years", $Years, "--months", $Months, "--profile", $Profile)
if ($DryRun) { $ArgsList += "--dry-run" }
if ($NonInteractive) { $ArgsList += "--non-interactive" }

Write-Host "[run] Launching global ERA5 dataset downloader first..." -ForegroundColor Green
& $VenvPy @ArgsList
exit $LASTEXITCODE
