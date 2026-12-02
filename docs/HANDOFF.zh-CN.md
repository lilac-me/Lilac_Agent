# Lilac Agent 0.2.0 团队交接

交接日期：2026-12-03。代码分支 `core/ascendc`，版本标签 `lilac-core-v0.2.0`。这是可复现的 AscendC Agentic RL 核心版本，已完成多算子 8 步真卡试训；当前可复现环境依赖既有 Ascend 镜像及内部算力银行适配器。

## 各组件负责什么

| 组件 | 输入与输出 | 主要代码 |
| --- | --- | --- |
| 数据适配 | KernelGen PyTorch 定义和 workloads → 冻结任务、工程骨架、train/val | `uni_agent/ascendc/`、`prepare_dataset.py` |
| Uni-Agent | 管理策略会话、工具执行、token/mask/logprob 与训练轨迹 | `uni_agent/framework/`、`gateway/` |
| cannbot skills | 指导代码生成、编译排错、精度修复和性能优化；按需进入模型上下文 | Polar 自带技能包、`uni_agent/skills.py` |
| Episode runner | 生成和修改完整工程、接收反馈、保留最优源码、独立终判 | `examples/ascendc_operator/managed_project.py` |
| Polar + 控制器 | 在独立平台 NPU 作业内编译/运行，返回真实用例结果和 skills 路由 | `examples/ascendc_operator/platform/`、外部 Polar |
| verl + VeOmni + vLLM | 策略推理、GRPO/FSDP2 更新、GDN CP、chunk loss、offload | 固定 `verl/` checkout、`patches/` 与训练镜像 |
| 结果与恢复 | TensorBoard、轻量逐步报告、完整 checkpoint 持久化与恢复 | `telemetry.py`、`report.py`、`checkpoints.py` |

[完整架构图与契约](../examples/ascendc_operator/ARCHITECTURE.zh-CN.md)。本版用独立平台作业承载 Polar 沙箱；训练容器无需 Docker daemon，判题卡也不计入 12 张训练卡。

## 接手部署顺序

1. 克隆交接标签，按 `upstream.lock.json` 恢复 verl；准备部署指南列出的 Ascend 镜像、Polar、模型、SDK 和数据版本。
2. 提供持久 CPU 控制机、共享目录、12 张训练 NPU，以及最多 4 张独立并发判题卡。配置自己的资源归属和已授权 job template。
3. 准备数据及完整技能包，启动远端判题控制器；先选少量算子完成原生判题验收，检查 reference、输入、ABI、真实设备结果与 reward 回传。
4. 启动训练 Ray 集群；填写路径、设备和端口，执行 preflight，再提交新 job。
5. 训练期间分别看 optimizer step、候选判题和最终 episode 指标；结束后导出报告，核实完整 checkpoint 回执。

逐条命令和参数在[部署与训练指南](../examples/ascendc_operator/DEPLOYMENT.zh-CN.md)。本仓库不包含模型、数据实体、个人凭据或可直接套用的资源授权。

```bash
git clone --branch lilac-core-v0.2.0 --single-branch --depth 1 https://github.com/lilac-me/Lilac_Agent.git
cd Lilac_Agent
python3 scripts/bootstrap_verl.py
uv pip install --no-deps -e ./verl -e .
```

## 已跑通与尚待解决

- 12 NPU / TP4 / CP4 / 256K 配置完成 8 个真实 optimizer step；23 种算子，88 条完成终判，35 条全用例通过；8 个完整 checkpoint 已上传核验。
- 53/88 条轨迹触及上下文上限。当前模型与训练入口按 256K 验证，尚未启用 YaRN 长窗口；扩容必须同步验证推理、训练位置编码、gateway 预算和 CP 显存。
- 317 个算子静态可加载；尚未全部完成真卡适配，也没有固定验证集的学习效果结论。多算子试训显式使用探索模式，不等于默认逐任务验收可以省略。
- 8 次基础设施失败主要涉及沙箱就绪或平台执行连接。个人授权到期、平台抢占和控制机重启仍需站点恢复机制。
- 退出清理存在 DataLoader 子进程警告；本轮在 8/8 更新、checkpoint 保存后出现，Ray 最终成功，持久化完整。正式长跑仍需整理该清理路径。

详细逐步数值、分母和实验范围见[8 步试训结果](ascendc/KERNELGEN-8STEPS.zh-CN.md)。不能将不同算子批次的 reward 上升当作固定任务能力提升。

## 这版整理包含什么

- 收入可选标量 schema 和 vLLM 回环端口修复；修复空设备用例计数导致实时监控崩溃。
- 将误导性的 `active_episodes` 改为 `unfinalized_episodes`，分开窗口截断与其他预算截断；新增以所有完成轨迹为分母的全用例通过率。
- 提供 `python -m uni_agent.ascendc.report`，由轻量记录导出逐步 reward/通过率和 JSON，避免依赖个人临时脚本。
- 修正安装包的验收源码夹具遗漏，保留最小配置、部署入口、固定依赖和完整 Git 历史。

后续开发从 `core/ascendc` 建分支；复现使用版本标签。变更任务/skills、模型、训练配置或源码后使用新的实验 job ID；旧轨迹和 checkpoint 继续保留。
