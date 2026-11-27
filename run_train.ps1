param(
    [int]$Epochs = 15,
    [int]$ImageSize = 640,
    [int]$Batch = 8,
    [string]$Device = "0",
    [string]$Name = "demo_v1",
    [string]$Weights = "downloads/pretrained/yolo11n-seg.pt",
    [string]$Dataset = "data/demo_v1/yolo/data.yaml",
    [switch]$Smoke
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = Join-Path $Root ".venv\Scripts\python.exe"
$env:YOLO_CONFIG_DIR = Join-Path $Root ".codex\ultralytics"
$LogDir = Join-Path $Root "final_results\logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$Log = Join-Path $LogDir ("train_{0}.log" -f $Name)
$Args = @((Join-Path $Root "scripts\train.py"), "--epochs", $Epochs, "--imgsz", $ImageSize, "--batch", $Batch, "--device", $Device, "--name", $Name, "--weights", $Weights, "--data", $Dataset)
if ($Smoke) { $Args += "--smoke" }
& $Python @Args 2>&1 | Tee-Object -FilePath $Log
if ($LASTEXITCODE -ne 0) { throw "Training failed; see $Log" }
