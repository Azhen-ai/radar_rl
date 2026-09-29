param(
    [string]$Config = "configs/default.yaml",
    [int]$Episodes = 0,
    [string]$Device = "cuda",
    [int[]]$Seeds = @(),
    [string]$Resume = "",
    [string]$OutputRoot = "runs\jointppo"
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    throw "Virtual environment missing. Run .\scripts\bootstrap.ps1 first."
}

$arguments = @((Join-Path $root "scripts\train_jointppo.py"), "--config", (Join-Path $root $Config), "--device", $Device, "--output-root", (Join-Path $root $OutputRoot))
if ($Episodes -gt 0) { $arguments += @("--episodes", $Episodes) }
if ($Seeds.Count -gt 0) { $arguments += "--seeds"; $arguments += $Seeds }
if ($Resume) { $arguments += @("--resume", (Join-Path $root $Resume)) }
& $python @arguments
