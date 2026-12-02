# 来源与版本

Lilac Agent 将此前交付的 AscendC Agentic RL 实现整理为可复现的核心训练版本。Python 包名继续使用 `uni_agent` 和 `verl`，避免改变已经验证的入口。

| 组件 | 来源 / 基线 |
|---|---|
| Uni-Agent | `https://github.com/verl-project/uni-agent`；上游基线 `2a9ce23`，本地既有集成提交 `5c2371d`、`c167d5e0bacda8f5599aa5c18da585ba6f82c4ad` |
| verl | `https://github.com/verl-project/verl`；`2bc6ac46043e31855cea194236ff7548c91817c8`，加已验证的 VeOmni/offload、位置编码队列及 vLLM 端口修改 |
| Polar（外部依赖） | `https://github.com/BryanChen408/ProRL-Agent-Server`；`e57fa7022c61045065cfb49a3cc3d48df1022f3a` |
| KernelGen（外部数据） | `https://gitcode.com/Ascend/ascendc-kernelgen-data`；`902a00e7c9492c15f4f8378017b57674fe6e8573` |

`core/ascendc` 从首版 `de87d471273b7beb23a6e97650a403e4a8db8dfb` 建立，保留 Uni-Agent 祖先提交。`main` 和 `lilac-v0.1.0` 保留完整首版。

本分支维护 Uni-Agent 中的 AscendC、Gateway、framework、skills、最小 Agent/工具/本地沙箱抽象，以及独立 Polar 判题控制器。训练 recipe 从原 quickstart 移到 `examples/ascendc_operator/recipe_npu.sh`，正式配置的训练参数保持一致。

verl 由 `scripts/bootstrap_verl.py` 按 `upstream.lock.json` 拉取固定提交，再应用 `patches/verl-ascend.patch`：4 个运行时文件和 1 个位置编码回归测试。保留 VeOmni/FSDP2/offload 适配、TransferQueue M-RoPE 布局修复和 vLLM 端口分配。GDN Ulysses CP、chunk loss 的镜像依赖仍见部署指南。生成的 `verl/` 不纳入本仓库；原始版权和 LICENSE 随官方 checkout 保留。

上游可选 `recipe` 子模块不用于此入口，bootstrap 不初始化它。Polar、cannbot skills、CANN SDK、数据和模型仍按部署指南在站点单独配置。

`docs/ascendc/evidence/` 保存标明日期和来源的真卡验收与结果汇总。0.2.0 的[交接说明](docs/HANDOFF.zh-CN.md)、[CPU 回归](docs/CORE.zh-CN.md)和[混合算子 8 步训练](docs/ascendc/KERNELGEN-8STEPS.zh-CN.md)分别记录交付范围、软件验证与实际训练结果；不把静态适配或 CPU 回归当作所有任务的真卡认证。
