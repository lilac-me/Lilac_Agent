# AscendC Agentic RL

统一入口：`python -m examples.ascendc_operator.launch preflight|train|resume CONFIG`。

- [部署与训练指南](DEPLOYMENT.zh-CN.md)
- [架构说明](ARCHITECTURE.zh-CN.md)
- [验证记录与边界](VALIDATION.zh-CN.md)
- [团队交接入口](../../docs/HANDOFF.zh-CN.md)
- [混合算子 8 步结果](../../docs/ascendc/KERNELGEN-8STEPS.zh-CN.md)

`prepare_dataset.py` 准备 PyTorch 任务、cannbot skills 和冻结的 reference；`managed_project.py` 负责完整工程生成、反馈修复、选优和独立终判；`platform/` 管理独立 Polar NPU 作业。

运行后使用 `python -m uni_agent.ascendc.report "$RUN_DIR" --output "$REPORT_DIR"` 导出逐步 reward、全用例通过数、未终判数和 token 截断数。分母说明见报告；原始训练记录保持不变。

本分支只保留完整 AscendC 工程训练路径。早期向量指令、系数拟合和特殊首批 replay 实验保存在 `main` / `lilac-v0.1.0` 的 Git 历史中。
