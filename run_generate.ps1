param(
    [int]$CountPerClass = 50,
    [int]$ImageSize = 640,
    [int]$Seed = 20261127,
    [string]$Classes = "",
    [string]$Output = "data/demo_v1/raw",
    [switch]$PreviewsOnly,
    [switch]$MultiObject
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = Join-Path $Root ".venv\Scripts\python.exe"
$Args = @((Join-Path $Root "scripts\generate_synthetic.py"), "--count-per-class", $CountPerClass, "--size", $ImageSize, "--seed", $Seed, "--output", $Output)
if ($Classes) { $Args += @("--classes", $Classes) }
if ($PreviewsOnly) { $Args += "--previews-only" }
if ($MultiObject) { $Args += "--multi" }
& $Python @Args
if ($LASTEXITCODE -ne 0) { throw "Synthetic renderer failed with exit code $LASTEXITCODE" }
