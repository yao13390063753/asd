param(
    [int]$CountPerClass = 100,
    [int]$ImageSize = 640,
    [int]$Seed = 20261127,
    [string]$RawOutput = "data/demo_monocular_pose_v1/raw",
    [string]$DatasetOutput = "data/demo_monocular_pose_v1/yolo_pose"
)
$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $Python)) { throw "Project Python environment not found: $Python" }
& $Python (Join-Path $ProjectRoot "scripts\generate_synthetic.py") `
    --count-per-class $CountPerClass --size $ImageSize --seed $Seed `
    --output $RawOutput --emit-3d --multi
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $Python (Join-Path $ProjectRoot "scripts\validate_3d_assets.py") --dataset $RawOutput
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $Python (Join-Path $ProjectRoot "scripts\build_monocular_pose_dataset.py") `
    --raw $RawOutput --output $DatasetOutput --seed $Seed --clean
exit $LASTEXITCODE
