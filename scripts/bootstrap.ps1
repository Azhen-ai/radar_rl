param(
    [string]$Python = "python",
    [switch]$SkipTests
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$venv = Join-Path $root ".venv"

& $Python --version
if (-not (Test-Path $venv)) {
    & $Python -m venv $venv
}

$venvPython = Join-Path $venv "Scripts\python.exe"
& $venvPython -m pip install --upgrade pip
& $venvPython -m pip install -r (Join-Path $root "requirements.txt")

if (-not $SkipTests) {
    & $venvPython -m pytest -q
}

Write-Host "Ready. Start training with: .\scripts\run_train.ps1"
