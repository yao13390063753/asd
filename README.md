# ASD Brick Recognition

Known-brick recognition project built from 20 corrected CAD meshes. The stable demo performs 2D instance segmentation; the active 3D track adds RGB-D ground truth, 6D pose conventions, and an assembly-ready output schema without breaking the existing demo.

## Current status

- Best checkpoint: `final_results/best.pt` (v4). The weights were fine-tuned through v1–v4; v4 used 1,350 synthetic training images and a 200-image synthetic holdout (281 instances).
- Holdout metrics: mask mAP@0.5 **0.797**, mask mAP@0.5:0.95 **0.711**. These are synthetic-only metrics, not real-camera accuracy. Classes 06, 16, 03, and 18 remain weaker.
- The demo supports webcam, image, and video input. Current webcam defaults match the original, more sensitive settings (confidence 0.35; optional person filtering and temporal stabilization are off).
- Real camera testing reported false detections on hands/clothing and unstable labels. Optional filters were tried, but user feedback found them less sensitive. The baseline is restored; the optional variants remain for A/B testing.
- This checkout has no real brick photos or videos. The current Codex session could not access a physical camera, so real-scene performance still needs a teammate's local test.

## 3D development status

The first 3D foundation is implemented:

- `configs/pose_catalog.yaml` defines relative mesh paths, mesh-to-metre scale, coordinate conventions, and placeholders for model symmetry and connectors.
- `scripts/generate_synthetic.py --emit-3d` emits RGB, uint16 depth in millimetres, instance masks, calibrated pinhole intrinsics, and per-instance model-to-camera 6D ground truth.
- `scripts/validate_3d_assets.py` validates the 20-model catalog and generated RGB-D/pose data.
- `schemas/pose_frame.schema.json` defines the future runtime contract for brick poses and assembly connections.

The current 640px monocular checkpoint is an **engineering baseline, not a deployable 6D model**. On the 400-image synthetic holdout it reached Box mAP50 0.669 and Pose mAP50 0.569. The stricter keypoint-to-SQPnP evaluation matched 428/582 instances and solved 412 poses, but median keypoint error was 129.1px, median translation error 84.0mm, and raw median rotation error 128.1 degrees; no solved pose met 5mm/10deg. The report is `final_results/monocular_pose_v1_640_evaluation.json`. The next iteration needs symmetry/correspondence-aware supervision or render-and-compare pose refinement before real-camera deployment.

The monocular baseline below now produces a 6D pose estimate, but it has **not** yet been validated on real webcam images. Symmetry and connector definitions are deliberately marked for human review instead of being guessed.

## Monocular webcam route

Because the current prototype has only a normal RGB webcam, the active baseline uses eight projected CAD bounding-box corners followed by calibrated OpenCV PnP:

```text
RGB frame -> YOLO pose keypoints -> class-specific CAD corners -> solvePnPRansac -> 6D model-to-camera pose
```

The generated dataset sets a custom `kpt_oks_sigmas` value for the eight virtual CAD-box corners. This prevents the keypoint loss from saturating on small objects; final quality is still judged by the stricter metric PnP evaluation below, not by OKS alone.

Prepare the 20-class synthetic keypoint dataset and train the pose model:

```powershell
.\run_prepare_monocular_pose.ps1 -CountPerClass 100 -ImageSize 640
.\run_train_monocular_pose.ps1 -Epochs 40 -ImageSize 640 -Batch 8 -Device 0
```

Evaluate the complete keypoint-to-PnP chain against the metric synthetic holdout. This reports detection matching, PnP success rate, translation error in millimetres, and raw rotation error in degrees:

```powershell
.\.venv\Scripts\python.exe .\scripts\evaluate_monocular_pose.py `
  --weights .\final_results\monocular_pose_best.pt `
  --imgsz 640 --device 0
```

The raw rotation metric does not yet account for equivalent rotations of symmetric bricks, so it can be pessimistic until `configs/pose_catalog.yaml` contains reviewed symmetry definitions.

Before metric webcam inference, calibrate the camera with a printed chessboard whose inner-corner count and square size match the command:

```powershell
.\.venv\Scripts\python.exe .\scripts\calibrate_webcam.py --source 0 --cols 9 --rows 6 --square-mm 20
.\.venv\Scripts\python.exe .\scripts\infer_monocular_pose.py --source 0 --show
```

The generated `final_results/monocular_pose_smoke.pt` only proves the training pipeline runs; it is not an accuracy checkpoint. Real metric distance depends on correct camera calibration and verified STL scale.

## Quick start

Windows PowerShell, from the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\run_demo.ps1 -Weights .\final_results\best.pt -Source 0
```

Press `q` to close the camera preview. For an image or video:

```powershell
.\.venv\Scripts\python.exe .\scripts\infer.py --weights .\final_results\best.pt --source .\path\to\image.jpg
.\.venv\Scripts\python.exe .\scripts\infer.py --weights .\final_results\best.pt --source .\path\to\video.mp4
```

## Optional first experimental camera settings

These use the same checkpoint, not different weights. They may suppress some clothing/person false positives but can also discard real bricks:

```powershell
.\run_demo.ps1 -Weights .\final_results\best.pt -Source 0 -Confidence 0.50 -PersonFilter -PersonFilterMode strict -Stabilize
```

## Generate and validate RGB-D/6D synthetic data

The default pilot generates classes 01, 06, and 16. Generated files are ignored by Git and validated immediately:

```powershell
.\run_generate_3d.ps1 -CountPerClass 10 -ImageSize 640
```

Generate all 20 classes or run validation independently:

```powershell
.\run_generate_3d.ps1 -AllClasses -CountPerClass 50 -ImageSize 640
.\.venv\Scripts\python.exe .\scripts\validate_3d_assets.py --dataset .\data\demo_3d_v1\raw
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Dataset bundle

Generated training/validation images and model binaries are too large for a normal Git commit and are intentionally excluded. The separate handoff archive is `asd_project_assets.zip` (about 394 MB); it contains the final 1,350/200 dataset, labels, counts, portable YAML, 20 corrected STL files, best/v3 checkpoints, and the official pretrained checkpoint. Extract it at the repository root. The currently received archive SHA-256 is `311988CC2211D33023B626A9DA305FFFC9F7514876D40FA819D9AA678B095FD9`.

To reproduce v4 training after unpacking the asset archive:

```powershell
.\run_train.ps1 -Epochs 8 -ImageSize 640 -Batch 8 -Device 0 -Name demo_v4_repro -Weights .\final_results\experiments\demo_v3_best.pt -Dataset .\data\demo_v4\yolo_v4\data.yaml
```

## Project files

- `scripts/`: synthetic rendering, dataset conversion, training, evaluation, and inference.
- `configs/demo_classes.yaml`: the 20 user-confirmed class IDs/names.
- `configs/pose_catalog.yaml`: metric CAD plus future symmetry/connector metadata.
- `schemas/pose_frame.schema.json`: 3D runtime/API output contract.
- `final_results/best.pt`: current best inference checkpoint.
- `final_results/FINAL_REPORT.md`, `EXPERIMENT_LOG.md`: results, limits, and iteration notes.
- `final_results/evaluation_v4_final_per_class.csv`: per-class synthetic holdout metrics.
- `requirements.txt`, `run_demo.ps1`, `run_generate.ps1`, `run_generate_3d.ps1`, `run_prepare_monocular_pose.ps1`, `run_train_monocular_pose.ps1`, `run_train.ps1`: environment and entry points.

HSV color labels are heuristic. Reliable real-world 6D pose estimation, connector annotation, assembly reconstruction, and UE/Vision Pro integration are the next milestones.
