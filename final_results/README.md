# final_results 使用说明

这里包含二十类积木分割基线、固定 05/06 双栏 Demo 和实验产物。环境依赖见仓库根目录 `requirements.txt`。本轮手部遮挡实验的最终权重选择及结果以 [HAND_OCCLUSION_REPORT.md](HAND_OCCLUSION_REPORT.md) 为准；[PAIR05_DEMO_REPORT.md](PAIR05_DEMO_REPORT.md) 中的原有微调指标已标为上一轮实验。

## 05 / 06 双栏与合成手部演示

在仓库根目录（含 `scripts/`、`configs/` 和启动脚本）运行：

- `run_pair05_demo.bat`：摄像头输入，显示实际预测与同步 CAD 网格。
- `run_pair05_simulation.bat`：已知位姿驱动的完整动作预演，不是识别结果。
- `run_pair05_occlusion_demo.bat`：程序生成的手部遮挡视频输入，运行实际模型推理；推理器只接收图像和内参，不接收真实类别、掩膜、位姿或连接标注。

按用户“扣在一起就当插上了”的演示定义，销与孔口对齐接触或浅插入即可进入连接确认，不要求插到底；普通框重叠或碰到其他部位不算。仍需轴线和横向偏差通过检查，并至少 3 个新鲜样本持续 0.5 秒。缺失、过期、暂存旧帧或待确认位姿返回 `unknown` 并清空确认进度，不补造位姿。界面显示的是几何估计，物理连接和真实手持准确率尚未验证。

合成手部演示明确标注输入来源；它和已知位姿预演是两种不同模式。按 `C` 切到摄像头、`V` 切到已知位姿预演，`Q` 退出。合成视频的内参不会沿用到物理摄像头。

## 运行资源交接

将 `pair05_runtime_assets.zip` 解压到与本轮代码对应的**仓库根目录**，保留包内 `final_results/`、`data/` 和 `configs/` 路径，不要多套一层 `asd/`。该包提供现有基线权重、最终选定的运行权重、朝向模型、全部 20 个 CAD 网格和有合成来源证明的回放；最终模型名称以包内清单及本轮报告为准。包内有逐文件 SHA-256 与使用说明，ZIP 旁另有整体校验文件。

代码通过 GitHub 交接，较大的权重和数据通过独立 ZIP 交接；`.venv`、Git 历史、凭据、摄像头录像和整个原始 `data.zip` 不在运行包内。依赖环境需按仓库说明另行安装。

可选的 `pair05_synthetic_reproduction.zip` 包含本轮合成数据、混合训练所需旧数据和旧验证原始掩膜，同样解压到仓库根目录。使用包内训练配置可复现准备好的数据流程，无需重新提取整个 `data.zip`；步骤见包内 `PAIR05_HANDOFF_README.txt`。

## 原二十类摄像头 Demo

在项目根目录 PowerShell 运行，按 `q` 退出：

```powershell
./run_demo.ps1 -Weights ./final_results/best.pt -Source 0
```

默认是原二十类 v4 基线推理设置：置信度 0.35，不启用人体过滤和跨帧确认。这与本轮固定 05/06 双栏模型选择分开记录。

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

- `best.pt`：原二十类 v4 基线权重；SHA-256 `129D0435444A4C3AF13C91C497F10C540372E71F7886E7AA511033E30CF694F5`。
- `pair05_best.pt`：上一轮固定 05/06 微调权重，本轮手部遮挡实验的比较基线。
- `rotation_regressor_v4_occlusion_best.pt`：CAD 路线使用的朝向模型；不是连接状态分类器。
- `HAND_OCCLUSION_REPORT.md`：本轮合成手部遮挡实验的最终选型、结果与限制。
- `PAIR05_DEMO_REPORT.md`：双栏流程、接触连接规则和上一轮实验记录。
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
