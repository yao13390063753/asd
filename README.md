# ASD Brick Recognition

Local 20-class brick instance-segmentation demo using YOLO11n-seg and synthetic renders generated from the corrected STL models.

## Current status

- Best checkpoint: `final_results/best.pt` (v4). The weights were fine-tuned through v1–v4; v4 used 1,350 synthetic training images and a 200-image synthetic holdout (281 instances).
- Holdout metrics: mask mAP@0.5 **0.797**, mask mAP@0.5:0.95 **0.711**. These are synthetic-only metrics, not real-camera accuracy. Classes 06, 16, 03, and 18 remain weaker.
- The demo supports webcam, image, and video input. Current webcam defaults match the original, more sensitive settings (confidence 0.35; optional person filtering and temporal stabilization are off).
- Real camera testing reported false detections on hands/clothing and unstable labels. Optional filters were tried, but user feedback found them less sensitive. The baseline is restored; the optional variants remain for A/B testing.
- This checkout has no real brick photos or videos. The current Codex session could not access a physical camera, so real-scene performance still needs a teammate's local test.

## Quick start

Windows PowerShell, from the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.un_demo.ps1 -Weights .\final_results\best.pt -Source 0
```

Press `q` to close the camera preview. For an image or video:

```powershell
.\.venv\Scripts\python.exe .\scripts\infer.py --weights .\final_results\best.pt --source .\path\to\image.jpg
.\.venv\Scripts\python.exe .\scripts\infer.py --weights .\final_results\best.pt --source .\path\to\video.mp4
```

## Optional first experimental camera settings

These use the same checkpoint, not different weights. They may suppress some clothing/person false positives but can also discard real bricks:

```powershell
.un_demo.ps1 -Weights .\final_results\best.pt -Source 0 -Confidence 0.50 -PersonFilter -PersonFilterMode strict -Stabilize
```

## Dataset bundle

Generated training/validation images and model binaries are too large for a normal Git commit and are intentionally excluded. The separate handoff archive is `collaboration_data/asd_project_assets.zip` (about 394 MB); it contains the final 1,350/200 dataset, labels, counts, portable YAML, 20 corrected STL files, best/v3 checkpoints, and the official pretrained checkpoint. Copy it beside this README and extract it at the repository root. The archive SHA-256 is `12C83DE37FD1EAEB09E530FB9841E172936B118F7DA269FA092AA6FE3D614063`.

To reproduce v4 training after unpacking the asset archive:

```powershell
.un_train.ps1 -Epochs 8 -ImageSize 640 -Batch 8 -Device 0 -Name demo_v4_repro -Weights .\final_results\experiments\demo_v3_best.pt -Dataset .\data\demo_v4\yolo_v4\data.yaml
```

## Project files

- `scripts/`: synthetic rendering, dataset conversion, training, evaluation, and inference.
- `configs/demo_classes.yaml`: the 20 user-confirmed class IDs/names.
- `final_results/best.pt`: current best inference checkpoint.
- `final_results/FINAL_REPORT.md`, `EXPERIMENT_LOG.md`: results, limits, and iteration notes.
- `final_results/evaluation_v4_final_per_class.csv`: per-class synthetic holdout metrics.
- `requirements.txt`, `run_demo.ps1`, `run_generate.ps1`, `run_train.ps1`: environment and entry points.

HSV color labels are heuristic. Current training deliberately randomized material color independently of class, so color is not yet a learned class cue. The project does not include headset integration, 6D pose estimation, or assembly-relation reconstruction.
