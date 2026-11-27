# final_results 使用说明

这是当前 20 类积木分割 Demo 和实验产物。训练环境依赖见项目根目录 `requirements.txt`。

## 摄像头 Demo

在项目根目录 PowerShell 运行，按 `q` 退出：

```powershell
./run_demo.ps1 -Weights ./final_results/best.pt -Source 0
```

默认是最初基线推理设置：当前最佳 v4 权重、置信度 0.35，不启用人体过滤和跨帧确认。

第一次加入的强过滤版本（同一权重，不是另一份 checkpoint）可选运行：

```powershell
./run_demo.ps1 -Weights ./final_results/best.pt -Source 0 -Confidence 0.50 -PersonFilter -PersonFilterMode strict -Stabilize
```

较温和过滤可将模式改为 `gentle`。过滤和稳定功能尚未在真实人物摄像头画面上验证。

## 图片与视频

```powershell
./.venv/Scripts/python.exe ./scripts/infer.py --weights ./final_results/best.pt --source ./path/to/image.jpg --conf 0.35 --device 0
./.venv/Scripts/python.exe ./scripts/infer.py --weights ./final_results/best.pt --source ./path/to/video.mp4 --conf 0.35 --device 0
```

图片或视频结果写入 `final_results/predictions`。输出包含类别、实例掩膜、置信度与 HSV 启发式颜色估计。

## 文件索引

- `best.pt`：当前最佳 v4 权重；SHA-256 `129D0435444A4C3AF13C91C497F10C540372E71F7886E7AA511033E30CF694F5`。
- `demo_classes.yaml`：20 类映射；`demo_v4_args.yaml`：训练参数。
- `evaluation_v4_final_per_class.csv`：最终合成验证集逐类指标。
- `runs/demo_v4/`：训练日志、曲线、混淆矩阵及 checkpoint。
- `runs/evaluation_v4_final/`：验证预测图、标签图和混淆矩阵。
- `experiments/`：v1–v4 权重；`EXPERIMENT_LOG.md` 记录迭代过程。
- `predictions_balanced/`、`video_predictions_balanced/`：0.40 置信度及温和过滤的合成示例。
- `video_predictions_baseline_restored/`：恢复初始基线的合成视频示例。
- `failure_cases/`：漏检案例、验证拼图和混淆矩阵。
- `FINAL_REPORT.md`：结果、限制与复现说明。

验证数据来自 STL 合成渲染。真实积木准确率尚未测得；摄像头可用性取决于运行该命令的 Windows 会话。
