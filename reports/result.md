# 当前实验结果

- 已依据用户确认的 20 类方案，使用修正 STL 生成 YOLO11n-seg 合成数据并训练四轮；旧错误 19 类权重与数据未复用。
- 最佳 v4：1,350 张训练图、200 张合成验证图；Mask mAP50 0.7967，Mask mAP50–95 0.7104；RTX 4060 Laptop GPU，峰值已分配显存约 1.45 GiB。
- v4 有逐类弱项，特别是 `brick_complete_03/06/16/18`。详见 `final_results/evaluation_v4_final_per_class.csv` 和 `final_results/FINAL_REPORT.md`。
- 最终权重已在单图、多实例合成图和 8 帧合成视频上运行。当前没有真实积木照片可作独立测试，物理摄像头也未连接验证，因此不报告真实场景准确率。
- Demo 命令和本地复现说明见 `final_results/README.md`。
