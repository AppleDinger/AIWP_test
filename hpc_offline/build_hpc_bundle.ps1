<#
.SYNOPSIS
Run on an internet-connected Windows 11 PC to build the full air-gapped Linux HPC bundle:
  - python_portable.tar.gz (Linux CPython 3.11)
  - wheelhouse/*.whl (Linux manylinux wheels for probed cuda12 or cuda13)
  - outputs/gc_cache/, outputs/fcn_cache/, outputs/pangu_cache/
Does NOT install Linux/CUDA wheels into your Windows .venv.
#>

param(
    [ValidateSet("cuda12", "cuda13", "auto")]
    [string]$Cuda = "auto",
    [ValidateSet("3.10", "3.11", "3.12")]
    [string]$PythonVersion = "3.11",
    [ValidateSet("all", "graphcast", "fourcastnet", "pangu")]
    [string]$Profile = "all",
    [switch]$PrefetchE2S,
    [switch]$WithDatasets,
    [switch]$DryRun,
    [switch]$NonInteractive
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoRoot

$VenvPy = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $VenvPy)) {
    Write-Host "[setup] Creating lightweight helper .venv..." -ForegroundColor Cyan
    if (Get-Command py -ErrorAction SilentlyContinue) {
        try { py -3.11 -m venv .venv } catch { python -m venv .venv }
    } else {
        python -m venv .venv
    }
    & $VenvPy -m pip install --upgrade pip
}

$ArgsList = @(
    "hpc_offline\build_hpc_bundle.py",
    "--profile", $Profile,
    "--python-version", $PythonVersion,
    "--cuda", $Cuda
)
if ($PrefetchE2S) { $ArgsList += "--prefetch-e2s" }
if ($WithDatasets) { $ArgsList += "--with-datasets" }
if ($DryRun) { $ArgsList += "--dry-run" }
if ($NonInteractive) { $ArgsList += "--non-interactive" }

Write-Host "[run] Building air-gapped Linux HPC bundle from Windows..." -ForegroundColor Green
& $VenvPy @ArgsList
exit $LASTEXITCODE
