param(
    [string]$Dataset = ".\data\demo_monocular_pose_v1\yolo_pose\data.yaml",
    [string]$Weights = "yolo11n-pose.pt",
    [int]$Epochs = 40,
    [int]$ImageSize = 640,
    [int]$Batch = 8,
    [string]$Device = "0",
    [string]$Name = "monocular_pose_v1",
    [string]$OutputName = "monocular_pose_best.pt",
    [int]$Patience = 20,
    [double]$Mosaic = 0.0,
    [double]$Translate = 0.0,
    [double]$Scale = 0.0,
    [double]$Erasing = 0.0,
    [switch]$Smoke
)
$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $Python)) { throw "Project Python environment not found: $Python" }
$TrainArgs = @(
    (Join-Path $ProjectRoot "scripts\train_monocular_pose.py"),
    "--data", $Dataset,
    "--weights", $Weights,
    "--epochs", $Epochs,
    "--imgsz", $ImageSize,
    "--batch", $Batch,
    "--device", $Device,
    "--name", $Name,
    "--output-name", $OutputName,
    "--patience", $Patience,
    "--mosaic", $Mosaic,
    "--translate", $Translate,
    "--scale", $Scale,
    "--erasing", $Erasing
)
if ($Smoke) { $TrainArgs += "--smoke" }
& $Python @TrainArgs
exit $LASTEXITCODE
