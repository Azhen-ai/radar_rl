param(
    [int]$Episodes = 0,
    [string]$Device = "cuda",
    [int[]]$Seeds = @(),
    [string]$OutputRoot = "runs\fw_fusion_autoregressive"
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
& (Join-Path $PSScriptRoot "run_train.ps1") `
    -Config "configs/fw_fusion_autoregressive.yaml" `
    -Episodes $Episodes `
    -Device $Device `
    -Seeds $Seeds `
    -OutputRoot $OutputRoot
