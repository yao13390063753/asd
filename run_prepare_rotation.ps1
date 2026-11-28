param(
    [string]$PoseDataset = ".\data\demo_monocular_pose_v1\yolo_pose",
    [string]$Raw = ".\data\demo_monocular_pose_v1\raw",
    [string]$Output = ".\data\demo_rotation_v1",
    [int]$Size = 224,
    [double]$Padding = 1.30,
    [switch]$FromRawSplit,
    [double]$ValRatio = 0.20,
    [int]$Seed = 20261128
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = Join-Path $Root ".venv\Scripts\python.exe"
$Arguments = @(
    (Join-Path $Root "scripts\build_rotation_crop_dataset.py"),
    "--pose-dataset", $PoseDataset,
    "--raw", $Raw,
    "--output", $Output,
    "--size", $Size,
    "--padding", $Padding,
    "--val-ratio", $ValRatio,
    "--seed", $Seed,
    "--clean"
)
if ($FromRawSplit) { $Arguments += "--from-raw-split" }
& $Python @Arguments
exit $LASTEXITCODE
