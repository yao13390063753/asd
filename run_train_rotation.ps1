param(
    [string]$Data = ".\data\demo_rotation_v1",
    [int]$Epochs = 30,
    [int]$Batch = 64,
    [string]$Device = "cuda",
    [string]$Output = ".\final_results\rotation_regressor_best.pt",
    [string]$RunDir = ".\final_results\rotation_regressor_v1",
    [double]$LearningRate = 0.0001,
    [string]$InitCheckpoint = ""
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = Join-Path $Root ".venv\Scripts\python.exe"
$Arguments = @(
    (Join-Path $Root "scripts\train_rotation_regressor.py"),
    "--data", $Data,
    "--epochs", $Epochs,
    "--batch", $Batch,
    "--device", $Device,
    "--output", $Output,
    "--run-dir", $RunDir,
    "--lr", $LearningRate
)
if ($InitCheckpoint) { $Arguments += @("--init-checkpoint", $InitCheckpoint) }
& $Python @Arguments
exit $LASTEXITCODE
