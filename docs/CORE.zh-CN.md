# AscendC 核心分支

`core/ascendc` 从 `lilac-v0.1.0` 建立。`main` 及原提交历史保留；本分支只收敛需要维护的源码，不改 reward、任务反馈或优化器算法。

## 保留的能力

| 路径 | 责任 |
|---|---|
| `uni_agent/ascendc/` | KernelGen / SFT 数据、任务身份、checkpoint、指标 |
| `uni_agent/tasks/ascendc/`、`uni_agent/skills.py` | Polar reward 契约和版本化 skills |
| `uni_agent/framework/`、`uni_agent/gateway/` | 策略调用、tokens / masks / logprobs、训练样本 |
| `uni_agent/agents/`、`tools/`、`sandbox/` | ReAct / Claude Code 接口、工具和本地抽象；生成内核仍由独立 Polar 作业执行 |
| `examples/ascendc_operator/` | 通用数据准备、完整工程迭代、最优源码、训练/恢复入口 |
| `examples/ascendc_operator/platform/` | 独立真卡判题、资源 ledger、控制器恢复及 skills 路由 |
| `patches/`、`upstream.lock.json` | 固定 verl 修改和配套 vLLM 通信端口补丁 |
| `tests/` | 原生 AscendC、Gateway、框架和依赖恢复回归 |

移除完整 verl 副本、未使用的 agent-aware router、SWE/视觉/多策略示例、其他云沙箱适配，以及早期 GELU 向量指令、系数拟合和初始 batch replay 实验。需要这些能力时查看完整首版，不把旧实验入口混入正式训练路径。

## 固定依赖

```bash
python3 scripts/bootstrap_verl.py
python3 scripts/bootstrap_verl.py --check
uv pip install --no-deps -e ./verl -e .
```

bootstrap 从官方仓库拉取固定 SHA，检查补丁摘要，应用 4 个运行时文件及 1 个位置编码测试的修改，并核对文件摘要。已有不同版本或用户修改时失败退出，不覆盖。可用 `--source /path/to/verl-git-mirror` 离线恢复同一个 SHA。

`verl/` 在部署时仍存在，但被 Git 忽略；它的上游文件不再是本项目的维护面。FSDP2/offload、GDN Ulysses CP、chunk loss 和位置编码修复仍保留。镜像、Polar、cannbot、SDK、模型和数据的站点依赖见[部署指南](../examples/ascendc_operator/DEPLOYMENT.zh-CN.md)。

## 当前交付：0.2.0

面向团队交接的入口为[交接说明](HANDOFF.zh-CN.md)，实际混合算子训练证据见[8 步结果](ascendc/KERNELGEN-8STEPS.zh-CN.md)。本轮整理保留训练算法与锁定依赖，补充结果导出、指标分母、部署说明和安装包夹具。

2026-12-02，在新的独立目录及测试 Ray 实例完成验证，未附着已有训练集群，也未重新启动训练：

| 检查 | 结果 |
| --- | --- |
| 维护规模 | 169 个文件；运行时与训练入口 16,196 行，测试另 16,006 行，均含注释/空行，不含生成的 verl 或 Git 历史 |
| 锁定依赖 | 从本地 Git 镜像恢复固定 verl SHA；补丁及文件摘要校验通过 |
| 完整 CPU 回归 | **902 passed, 6 skipped**，164.83 秒；使用 `bash scripts/validate_core.sh` |
| 原始记录核对 | 新 report 命令还原全部 8 步 reward、通过数和截断数；96 条启动 / 88 条完成 / 35 条全通过，未关联 session 为 0 |
| 实时统计 | 已测量 70 条；35/88 完成轨迹全通过与旧字段 35/70 分开记录；8 条无终判没有标为活跃进程 |
| 安装包 | `uni_agent-0.2.0-py3-none-any.whl` 构建成功；104 个文件，包含训练入口、配置及 2 份 C++ 验收夹具，不含 vendored verl |
| 文档和脚本 | 相对链接有效，19 段 shell 示例可解析；修改文件通过 diff 空白检查 |

安装包使用 `python -m pip wheel --no-deps --wheel-dir /tmp/lilac-core-wheels .` 的隔离构建环境。旧镜像自带 setuptools 不能解析本项目的 PEP 621 许可证声明；不要通过 `--no-build-isolation` 绕过 `setuptools>=77` 要求，也无需升级训练环境中的运行依赖。完整回归含可选依赖跳过项及上游弃用警告；CPU 通过不代替新增任务的 NPU 验收。

## 历史精简验证：2026-11-27

本次验证在隔离 checkout 中进行，不覆盖已有训练目录、checkpoint 或日志。依赖恢复需与首版逐文件比较，训练启动参数需保持一致；CPU 回归与 Hydra 预检不等同于重新跑了一轮 NPU 训练。

2026-11-27 验证结果：

| 检查 | 结果 |
|---|---|
| 维护文件 | 1,838 → 161 个；不计 Git 历史与部署时生成的 verl checkout |
| 运行时与训练入口 | 16,057 行 Python/Shell/C++；测试另 15,886 行，均包含注释/空行 |
| 所有已跟踪文本 | 约 3.34 万行，包含测试、文档和补丁 |
| verl 恢复 | 官方仓库锁定 SHA 可获取；463 个运行时及新增回归文件与首版逐字节一致 |
| 训练 recipe | 正式配置展开的 124 个 argv 参数与首版一致 |
| CPU 完整回归 | **890 passed, 6 skipped**，157.35 秒；包含真实 KernelGen catalog、skills/修复/选优、reward、checkpoint、Gateway/Ray 和依赖恢复 |
| 实际镜像 Hydra 预检 | **通过**；12 NPU、TP4、CP4、256K、chunk loss、CPU/activation offload |
| 安装包 | 隔离构建 wheel 成功；训练入口、脚本和配置在包内，无 vendored verl |

测试命令（在匹配的 CPU/Ascend 依赖环境内，测试插件单独安装）：

```bash
export PYTHONPATH="$TEST_DEPS:$UNI_ROOT:$UNI_ROOT/verl:$POLAR_ROOT/src"
export ASCENDC_KERNELGEN_ROOT="$DATASET_ROOT/rl-seed-task" ASCENDC_POLAR_ROOT="$POLAR_ROOT"
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
# 使用独立的测试 Ray，不附着训练集群。
RAY_ADDRESS=local RAY_TMPDIR=/tmp/lilac-core-ray-tests \
  "$TRAIN_PYTHON" -m pytest -p pytest_asyncio.plugin -q tests
"$TRAIN_PYTHON" -m pip wheel --no-deps --wheel-dir /tmp/lilac-core-wheels .
```

11 月 27 日的完整回归最终在 SWE CPU 开发机完成。最初在现有 NPU worker 上的扩展回归遇到 `/proc` 无进程视图，Ray 初始化失败，因此未把该次失败归为代码通过；切到 CPU 环境后完成上表结果。重新提交 NPU 训练前仍需检查 worker 的 `/proc`、设备和 Ray 状态。当日精简验证未重新训练；后续混合算子训练及首版真卡证据见[验证记录](../examples/ascendc_operator/VALIDATION.zh-CN.md)。
