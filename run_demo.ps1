param(
    [string]$Weights = ".\final_results\best.pt",
    [string]$Source = "0",
    [double]$Confidence = 0.35,
    [switch]$PersonFilter,
    [switch]$Stabilize,
    [ValidateSet("strict", "gentle")]
    [string]$PersonFilterMode = "strict"
)
$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$InferArgs = @((Join-Path $ProjectRoot "scripts\infer.py"), "--weights", $Weights, "--source", $Source, "--conf", $Confidence, "--show")
if ($PersonFilter) { $InferArgs += @("--person-filter", "--person-filter-mode", $PersonFilterMode) }
if ($Stabilize) { $InferArgs += "--temporal" }
& $Python @InferArgs
