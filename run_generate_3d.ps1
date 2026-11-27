param(
    [int]$CountPerClass = 10,
    [int]$ImageSize = 640,
    [int]$Seed = 20261127,
    [string]$Output = "data/demo_3d_v1/raw",
    [string]$Classes = "0,5,15",
    [switch]$AllClasses,
    [switch]$SingleObjectOnly
)
$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $Python)) {
    throw "Project Python environment not found: $Python"
}
$GenerateArgs = @(
    (Join-Path $ProjectRoot "scripts\generate_synthetic.py"),
    "--count-per-class", $CountPerClass,
    "--size", $ImageSize,
    "--seed", $Seed,
    "--output", $Output,
    "--emit-3d"
)
if (-not $AllClasses) { $GenerateArgs += @("--classes", $Classes) }
if (-not $SingleObjectOnly) { $GenerateArgs += "--multi" }
& $Python @GenerateArgs
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $Python (Join-Path $ProjectRoot "scripts\validate_3d_assets.py") --dataset $Output
exit $LASTEXITCODE
