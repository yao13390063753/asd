# ASD Brick Recognition

Known-brick recognition project built from 20 corrected CAD meshes. The baseline demo performs 2D instance segmentation; the experimental 3D track adds RGB-D ground truth, 6D pose estimates, and an output schema with placeholders for assembly connections.

## 手机拍摄、电脑识别（2026-11-29）

新增 `启动手机摄像头.bat`：iPhone 和电脑在同一个 Wi-Fi，手机扫码打开 Safari 采集后置摄像头，电脑运行现有 05 / 06 模型和 CAD 双栏界面，并返回结果供手机查看。首次需要按页面说明设置本项目的局域网 HTTPS 证书。完整步骤和限制见 [手机摄像头说明](PHONE_CAMERA_README.md)。

这个入口默认使用 `pair05_real_best.pt`：已由两段私人视频抽出的 21 张训练图做小样本微调，另有 7 张验证与 9 张保留测试。结果和运行资产要求见 [实拍微调记录](REAL_FINETUNE_REPORT.md)。真实视频和权重不在 Git 中，旧合成运行包也不含新实拍权重，需向负责人另取。误检有所减少，05 遮挡和两块同时识别仍不稳定，3D / 插合没有得到准确性验证。下方“尚无真实数据”描述的是此前合成实验阶段。

## 最新交接：05 / 06 手部遮挡实验

现在的演示主线是固定 05 / 06 两块积木：摄像头预测编号和轮廓，再估计位姿，右侧投影对应 STL。按用户约定，杆孔对齐后接触或浅插入即可作为“扣合 / 插合”的几何估计；仍需持续确认，画面重叠不算连接。

已增加程序生成的三维手掌、可弯曲手指和袖口，直接参与深度遮挡。新数据有 320 张训练、80 张验证、80 张独立测试图，包含近而未扣合、方向不对、只有手和没有积木的反例。训练、验证、测试使用不同种子和手势组。**目前没有真实测试集，这些结果不能代表实物准确率。** 当前模型选择、实际指标和局限见 [手部遮挡报告](final_results/HAND_OCCLUSION_REPORT.md)。

![合成训练样例：可见积木轮廓与手部遮挡](reports/pair05_hand_occlusion_preview.jpg)

| 双击入口 | 实际运行的内容 |
|---|---|
| `启动双积木Demo.bat` | 打开电脑摄像头，运行实际分割和位姿模型 |
| `启动手部遮挡测试.bat` | 播放合成手部遮挡视频，运行实际模型；不向模型提供真值 |
| `启动双积木仿真预演.bat` | 已知 CAD 位姿的流程动画，明确标注不是模型识别成绩 |

摄像头和合成视频入口都显示左侧输入、右侧虚拟 CAD。按 `C` 切到摄像头，`V` 切到流程动画，`Q` 退出；从合成视频切相机时会清除合成内参。视频是四个固定场景中手的移动样例，不是连续拍摄的插合动作。

### 同学拿到源码后如何运行

1. 克隆本仓库。另从项目负责人取得 `pair05_runtime_assets.zip`，**解压到仓库根目录**，让 `final_results/*.pt` 和 `data/bricks_corrected/*.stl` 落在正确位置。Git 不包含权重、大规模数据或私人相机录像。
2. 使用 Python 3.10 创建项目虚拟环境并安装本轮实际验证的依赖：

   ```powershell
   py -3.10 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements-pair05.txt
   .\.venv\Scripts\python.exe -c "import torch; print(torch.cuda.is_available())"
   ```

3. 双击上述入口；当前工程也支持上级目录已有的 `.venv`。本机实际验证环境见手部遮挡报告。没有 NVIDIA GPU 时可用 `run_pair05_demo.bat --device cpu` 尝试运行，但 CPU 帧率未验证。
4. 复现实验另解压 `pair05_synthetic_reproduction.zip`。它包含新合成数据、旧训练复习样本、原验证掩膜和实验记录；源码脚本及具体命令见报告。两个 ZIP 都附有 SHA-256 和逐文件清单。

代码、说明、测试及小型合成示例在 GitHub 协作；ZIP 单独传给同学。运行包包含原通用模型、原双积木模型、当前选择模型和朝向权重，旧版本保留便于对照。

## Historical 20-class baseline

- Best checkpoint: `final_results/best.pt` (v4). The weights were fine-tuned through v1–v4; v4 used 1,350 synthetic training images and a 200-image synthetic holdout (281 instances).
- Holdout metrics: mask mAP@0.5 **0.797**, mask mAP@0.5:0.95 **0.711**. These are synthetic-only metrics, not real-camera accuracy. Classes 06, 16, 03, and 18 remain weaker.
- The demo supports webcam, image, and video input. Current webcam defaults match the original, more sensitive settings (confidence 0.35; optional person filtering and temporal stabilization are off).
- Real camera testing reported false detections on hands/clothing and unstable labels. Optional filters were tried, but user feedback found them less sensitive. The baseline is restored; the optional variants remain for A/B testing.
- The latest CAD pose demo has run on the local camera. User feedback reports unstable positions and detections; there is no labelled real-video benchmark or validated assembly detector yet.

## 05 / 06 双栏 Demo（2026-11-29）

本轮已固定积木 05（带杆斜面块）和 06（带孔方块），优先展示完整流程。双击 `run_pair05_demo.bat` 启动摄像头；双击 `run_pair05_simulation.bat` 启动仿真预演。上级项目目录也有中文入口 `启动双积木Demo.bat` 与 `启动双积木仿真预演.bat`。

- 左侧：相机画面、预测轮廓、编号和估计位姿；右侧：真实 STL 三角网格，使用同一相机内参与位姿投影。模型未解出或丢失时不会补造一个位置。
- `C` 切换摄像头；`V` 切换仿真预演；`R` 选择工作区；`F` 切换全画面；`+/-` 调整阈值；`S` 保存当前界面及带来源说明的 JSON；`Q` 退出。
- 摄像头使用实际分割/朝向模型；只接受预测的 05 / 06，不把其他类别改名成这两类。两个类别分别跟踪，避免框交叉后互换编号。
- 仿真预演展示分离、靠近、插入、共同旋转、拔出。它使用已知 CAD 位姿，顶部明确标注“不是识别结果”，不能视为摄像头识别成绩。
- 插合模块检查杆孔轴线、横向偏差、插入深度及连续时间，输出分离、候选、疑似插合或无法确认。连接器由 STL 推导，未经过实物验证；不会将判断结果反过来吸附或移动模型来制造吻合。
- 尚无实拍验证集、实测相机标定或物理尺度核验。原尺度使 06 宽度为 2 mm，因此画面的毫米值仅代表继承的 CAD 尺度，不能作为实际测量。遮挡和朝向错误仍会影响虚拟模型同步。

命令行支持图片、视频及无窗口验证，例如：

```powershell
..\.venv\Scripts\python.exe .\scripts\pair05_demo.py --mode simulation --max-frames 60 --save-last
..\.venv\Scripts\python.exe .\scripts\pair05_demo.py --source .\example.jpg --calibration .\example_camera.yaml --save-last
```

原有二十类及三维 Demo 入口保留。双栏界面的输出放在 `final_results/pair05_demo/`。连接几何说明和候选变换位于 `configs/pair_05_06.yaml`；几何核验记录位于 `final_results/pair05_geometry/`。

前一轮的 `final_results/pair05_best.pt` 仅适用于 05/06：267 张合成训练图微调 15 轮后，80 张合成验证图上 06 检出率由 13.8% 提升到 65.5%，总体误检从 4 个增至 11 个。当前入口优先加载手部遮挡实验选出的 `pair05_occlusion_best.pt`，旧权重保留用于回退；当前实际指标见上方手部遮挡报告。历史细节见 [双积木报告](final_results/PAIR05_DEMO_REPORT.md)。

## 可选：固定双积木的真实采集

当前固定类别为 05 / 06，不贴标记。上面的双栏 Demo 提供实验性的几何插合估计；若要训练真实画面的连接分类器，仍需明确实物连接完成标准并补采数据。两个框重叠、共同移动或三维坐标接近，都不能直接判定已连接。

真实画面状态分类与连续确认是后续可选改进。**真实状态分类器尚未训练，以下工具只采集人工标注片段。当前双栏 Demo 不需要先运行采集器。**

采集入口是 `scripts/collect_pair_demo.py`。在本地 `asd` 目录用已有的上级虚拟环境运行；将三个占位值替换为用户确定的值：

```powershell
..\.venv\Scripts\python.exe .\scripts\collect_pair_demo.py --class-a <A编号> --class-b <B编号> --connection-rule "<明确的连接完成标准>"
```

类别编号采用 `reports/corrected_classes_overview.png` 中的 01–20。操作：

- `R` 选择工作区域；视频只保存该区域。启动后不自动录像。
- `0` 无积木；`1` 只有 A；`2` 只有 B；`3` 两块分离；`4` 靠近/接触但未达到连接标准；`5` 达到连接标准；`6` 接口被遮挡或无法判断。
- 先摆好当前状态，按空格，倒计时 3 秒后录制 8 秒。片段内可转动，但应保持所选状态；状态改变或提前结束的片段不用于训练。部分插入归哪类由约定规则决定。
- `T` 切换训练/测试；`Q` 或 Esc 退出。训练与测试应分别录制整段片段，最好更换采集批次、动作、视角和背景，不能随机拆分相邻帧。

输出在 `data/real_pair_demo/<session>/<train或test>/<clip>/`，包含 `clip.avi` 和带类别、规则、状态、时间戳的 `metadata.json`。中断和质量不足片段标记为无效；后续只读取 `completed` 和 `valid_example` 都为真的片段。每次最多 60 段，每段最多 80 帧；磁盘不足 1 GiB 时停止采集。素材由 Git 忽略，不自动上传。

需重点覆盖“靠近但未插合”的反例、连接后转动和接头遮挡。最终测试需统计误报连接、漏报、确认延迟及无法确认比例。工具的摄像头外逻辑与命令行已测试；真实录制界面和插合识别效果仍待实测。

## 3D development status

The first 3D foundation is implemented:

- `configs/pose_catalog.yaml` defines relative mesh paths, mesh-to-metre scale, coordinate conventions, and placeholders for model symmetry and connectors.
- `scripts/generate_synthetic.py --emit-3d` emits RGB, uint16 depth in millimetres, instance masks, calibrated pinhole intrinsics, and per-instance model-to-camera 6D ground truth.
- `scripts/validate_3d_assets.py` validates the 20-model catalog and generated RGB-D/pose data.
- `schemas/pose_frame.schema.json` defines the future runtime contract for brick poses and assembly connections.

The 640px keypoint-to-SQPnP checkpoint is an **engineering baseline, not a deployable 6D model**. On the 400-image synthetic holdout it reached Box mAP50 0.669 and Pose mAP50 0.569. The stricter evaluation matched 428/582 instances and solved 412 poses, but median keypoint error was 129.1px, median translation error 84.0mm, and raw median rotation error 128.1 degrees; no solved pose met 5mm/10deg. The report is `final_results/monocular_pose_v1_640_evaluation.json`. A newer mask/CAD route described below substantially improves metric translation, while rotation and real-camera generalization remain active work.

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

`scripts/evaluate_monocular_pose.py` also reports candidate-symmetry-aware rotation error using `configs/symmetry_candidates.yaml`. These symmetries are generated from CAD geometry and still require human review.

Before metric webcam inference, calibrate the camera with a printed chessboard whose inner-corner count and square size match the command:

```powershell
.\.venv\Scripts\python.exe .\scripts\calibrate_webcam.py --source 0 --cols 9 --rows 6 --square-mm 20
.\.venv\Scripts\python.exe .\scripts\infer_monocular_pose.py --source 0 --show
```

The generated `final_results/monocular_pose_smoke.pt` only proves the training pipeline runs; it is not an accuracy checkpoint. Real metric distance depends on correct camera calibration and verified STL scale.

## Symmetry-aware mask/CAD pose route

### Local webcam integration (2026-11-28)

Double-click **`启动最新版三维Demo.bat`** in Windows File Explorer. This launches
`scripts/cad_pose_demo.py`, combining actual YOLO segmentations from `final_results/best.pt`
with the newly supplied `final_results/rotation_regressor_v4_occlusion_best.pt` and the
20 meshes in `data/bricks_corrected/`. The two checkpoints and meshes must all be present.
The launcher uses the checkout's `.venv` or the parent project's existing `.venv`.

The new window is named **ASD Latest CAD Pose v4**. Green contours are predicted masks;
yellow boxes and RGB axes show the estimated CAD pose. The Chinese panel shows XYZ and
Euler XYZ angles (Rz * Ry * Rx, model to OpenCV camera coordinates), as well as failures.
The runtime uses predicted classes and masks; it does not read ground-truth labels.
YOLO mask coordinates must align with the original frame, and calibrated frames are
undistorted before segmentation and pose calculation.

Without `configs/camera_calibration.yaml`, the launcher explicitly enables an **uncalibrated
preview** with an assumed 60-degree horizontal field of view. Distances are estimates,
not measurements. With real calibration, CAD scale and model accuracy still require
verification. The original report's 0.87mm result used oracle masks/classes; it is not
the accuracy of this camera integration. Classification errors can also produce wrong poses.
The automatically proposed symmetries are not treated as authoritative runtime labels.

Live previews retain temporal confirmation (3 frames), class change confirmation (5 frames),
short labelled holds and pose smoothing. The default admission threshold is 0.50; confirmed
tracks can continue at 0.35. These filters add a small delay and do not eliminate persistent
background false positives. Still-image inference bypasses temporal confirmation.

- **R**: drag a work region, then Enter; **F**: toggle full frame / default region.
- **+ / -**: raise / lower the admission threshold; **Q / Esc**: quit.
- **S**: save a screenshot and experimental pose JSON in `final_results/cad_pose_preview/`.
- `run_cad_pose_demo.bat --source 1` selects another camera.

The old `run_demo.ps1` remains the 2D-only entry point; the new launcher above is required
to see the newly integrated rotation/CAD route. Image/video/headless examples:

```powershell
..\.venv\Scripts\python.exe scripts\cad_pose_demo.py --source image.png --calibration camera.yaml
.\run_cad_pose_demo.bat --source clip.mp4 --no-show --max-frames 30 --save-last
```

The active experimental route separates orientation from metric translation:

```text
RGB instance crop + known class -> class-conditioned rotation regressor
instance mask + CAD mesh + camera intrinsics + predicted rotation -> metric translation
rotation + translation -> model-to-camera 6D pose
```

Generate reviewable axis-aligned symmetry candidates, prepare isolated rotation crops, and train the shared rotation model:

```powershell
.\.venv\Scripts\python.exe .\scripts\analyze_model_symmetries.py
.\run_prepare_rotation.ps1
.\run_train_rotation.ps1 -Epochs 30 -Device 0
```

The latest v4 synthetic evaluation uses 582 occluded instances. Candidate-symmetry-aware rotation error is 37.95 degrees median (18.21% within 20 degrees). Combining predicted rotation with the ground-truth instance mask and class gives 0.87mm median translation error and 4.00mm at the 90th percentile; 17.87% of poses meet 5mm/20 degrees. The corresponding reports are `final_results/rotation_regressor_v4_occluded_evaluation.json` and `final_results/rotation_mask_pose_v4_evaluation.json`.

These numbers are an intermediate feasibility result, not end-to-end webcam accuracy: evaluation still supplies the true class, visible-instance mask, and synthetic camera intrinsics. The automatically proposed symmetries cover only discrete axis-aligned rotations and need manual confirmation. The next engineering steps are to connect the existing instance segmenter, calibrate the real webcam, score multiple rotation hypotheses with CAD silhouettes, and then reconstruct inter-brick connections.

Reproduce the two formal evaluations:

```powershell
.\.venv\Scripts\python.exe .\scripts\evaluate_rotation_regressor.py `
  --checkpoint .\final_results\rotation_regressor_v4_occlusion_best.pt `
  --data .\data\demo_rotation_v1 --split val --device 0 `
  --output .\final_results\rotation_regressor_v4_occluded_evaluation.json

.\.venv\Scripts\python.exe .\scripts\evaluate_rotation_mask_pose.py `
  --checkpoint .\final_results\rotation_regressor_v4_occlusion_best.pt `
  --data .\data\demo_rotation_v1 --raw .\data\demo_monocular_pose_v1\raw `
  --split val --device 0 --output .\final_results\rotation_mask_pose_v4_evaluation.json
```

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
- `configs/symmetry_candidates.yaml`: automatically proposed discrete CAD symmetries; review is required.
- `schemas/pose_frame.schema.json`: 3D runtime/API output contract.
- `final_results/best.pt`: current best inference checkpoint.
- `final_results/FINAL_REPORT.md`, `EXPERIMENT_LOG.md`: results, limits, and iteration notes.
- `final_results/evaluation_v4_final_per_class.csv`: per-class synthetic holdout metrics.
- `requirements.txt`, `run_demo.ps1`, `run_generate.ps1`, `run_generate_3d.ps1`, `run_prepare_monocular_pose.ps1`, `run_train_monocular_pose.ps1`, `run_prepare_rotation.ps1`, `run_train_rotation.ps1`, `run_train.ps1`: environment and entry points.

HSV color labels are heuristic. Reliable real-world 6D pose estimation, connector annotation, assembly reconstruction, and UE/Vision Pro integration are the next milestones.
