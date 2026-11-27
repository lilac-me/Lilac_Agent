# AscendC Agentic RL

统一入口：`python -m examples.ascendc_operator.launch preflight|train|resume CONFIG`。

- [部署与训练指南](DEPLOYMENT.zh-CN.md)
- [架构说明](ARCHITECTURE.zh-CN.md)
- [验证记录与边界](VALIDATION.zh-CN.md)

`prepare_dataset.py` 准备 PyTorch 任务、cannbot skills 和冻结的 reference；`managed_project.py` 负责完整工程生成、反馈修复、选优和独立终判；`platform/` 管理独立 Polar NPU 作业。

本分支只保留完整 AscendC 工程训练路径。早期向量指令、系数拟合和特殊首批 replay 实验保存在 `main` / `lilac-v0.1.0` 的 Git 历史中。
