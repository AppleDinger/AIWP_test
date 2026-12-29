<#
.SYNOPSIS
Setup Windows 11 local `.venv` for GRIB inspection, subset sanity plots, CSV checks, and gated comparison.
Intentionally does NOT install Linux CUDA12 wheels or full global GPU inference stacks.
#>

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoRoot

function Resolve-PreferredPython {
    if (Get-Command py -ErrorAction SilentlyContinue) {
        foreach ($ver in @("-3.11", "-3.12", "-3.10")) {
            try {
                $out = & py $ver --version 2>$null
                if ($LASTEXITCODE -eq 0) {
                    Write-Host "[info] Found preferred Python ($ver): $out" -ForegroundColor Green
                    return @("py", $ver)
                }
            } catch {}
        }
    }
    $fallback = (Get-Command python -ErrorAction SilentlyContinue)
    if (-not $fallback) {
        throw "Python not found in PATH. Install Python 3.11 (recommended) or 3.12 from python.org."
    }
    $verOut = & python --version 2>&1
    Write-Host "[WARN] Using default python ($verOut). Python 3.10-3.12 is recommended; 3.13/3.14 cannot run jax/graphcast." -ForegroundColor Yellow
    return @("python")
}

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    $pyCmd = Resolve-PreferredPython
    Write-Host "[setup] Creating Windows .venv..." -ForegroundColor Cyan
    if ($pyCmd.Count -eq 2) {
        & $pyCmd[0] $pyCmd[1] -m venv .venv
    } else {
        & $pyCmd[0] -m venv .venv
    }
}

$VenvPy = Join-Path $RepoRoot ".venv\Scripts\python.exe"
Write-Host "[setup] Activating .venv and installing requirements-windows.txt..." -ForegroundColor Cyan
& $RepoRoot\.venv\Scripts\Activate.ps1
& $VenvPy -m pip install --upgrade pip
& $VenvPy -m pip install -r requirements-windows.txt

Write-Host "[check] Running Windows local environment guards..." -ForegroundColor Cyan
& $VenvPy -m common.env_checks --mode windows_local

Write-Host "[PASS] Windows local environment ready. Activate anytime with: .\.venv\Scripts\Activate.ps1" -ForegroundColor Green
