# Lilac Agent — NPU 训练 / L20 判题开发分支

基于 Uni-Agent / verl 的 AscendC Agentic RL 框架：输入 PyTorch 算子任务，策略通过 cannbot skills 生成并迭代 AscendC 工程，由独立 Polar NPU 作业编译、校验精度与性能，再用 ladder reward 进行 GRPO 训练。

```mermaid
flowchart LR
  D[KernelGen tasks] --> A[Uni-Agent + cannbot skills]
  A <--> V[vLLM policy inference]
  A --> P[Independent Polar NPU judge]
  P --> F[Compiler / device feedback + skill routing]
  F --> A
  A --> B[Best candidate + fresh final judgment]
  B --> R[Polar ladder reward]
  R --> T[verl GRPO / FSDP2 / GDN CP]
  T --> V
```

本分支 `core/ascendc` 只维护算子 Agent 训练主链路。交接版本为 **0.2.0**；完整首版保留在 `main` / `lilac-v0.1.0`。上游 verl 使用固定提交和经校验的补丁，在部署时恢复。

## 异构判题开发分支

当前 `feat/a100-l20-cuda` 从 `feat/npu-l20-judge` 扩展 **A100 16 卡训推 + L20 4 卡 CUDA C++ 判题**。GPU 多节点入口与部署要求见 [纯 GPU 配置](examples/cuda_operator/A100-L20.zh-CN.md)。下方历史成绩仍属于原 AscendC 实验，不能作为本次 GPU 训练结果。

## 从这里开始

- [团队交接说明](docs/HANDOFF.zh-CN.md)：组件职责、部署顺序、当前结果与下一步。
- [部署与训练指南](examples/ascendc_operator/DEPLOYMENT.zh-CN.md)：环境、数据、skills、判题服务、训练、恢复和 TensorBoard。
- [架构说明](examples/ascendc_operator/ARCHITECTURE.zh-CN.md)：任务/源码身份、Agent 工作流、沙箱边界与恢复协议。
- [验证记录](examples/ascendc_operator/VALIDATION.zh-CN.md)与[多算子 8 步结果](docs/ascendc/KERNELGEN-8STEPS.zh-CN.md)：真实验收、训练数据及尚未验证的范围。
- [训练配置模板](examples/ascendc_operator/train.example.json)与[站点配置模板](examples/ascendc_operator/platform/site.example.json)。
- [上游来源与本版打包方式](UPSTREAM.md)。

## 当前能力

- 通用 KernelGen 数据加载：317 个算子、3,671 个 workload 的静态解析与 reference 生成；支持 tensor、标量、可选输入、tensor list/custom generator，默认按算子划分训练与验证集。
- cannbot 原角色及 skills 按需调用；Polar 反馈带回下一步 skills 路由，保留最优源码并独立终判。轮数、生成检查和 token 预算耗尽均记录截断。
- 判题控制器常驻远端，使用平台顶层作业隔离，无需 Docker-in-Docker；包含创建/释放 ledger、重启恢复和认证健康检查。
- 已验证 Qwen 27B / 12 NPU / TP4 / Ulysses CP4 / 256K 配置；保留 GDN AscendC、chunk loss、FSDP2 CPU offload 和 activation offload。
- 每步 checkpoint 异步持久化，支持普通断点恢复；TensorBoard 分别展示 optimizer step、episode 和候选判题指标。

`dataset/` 的 SFT/已有 Agent 轨迹与 `rl-seed-task/` 在线 RL 任务使用独立入口，不把历史回答当作当前策略 rollout。

## AscendC 基线快速使用

先按部署指南配置匹配的 Ascend 镜像、Polar、模型和共享目录。首次运行 bootstrap 从官方仓库恢复 `upstream.lock.json` 固定的 verl，并应用本仓库补丁；生成的 `verl/` 被 Git 忽略。不会自动覆盖已有修改。

```bash
git clone --branch core/ascendc --single-branch --depth 1 https://github.com/lilac-me/Lilac_Agent.git
cd Lilac_Agent
python3 scripts/bootstrap_verl.py
# 在匹配的既有训练环境内安装，避免自动升级镜像依赖：
uv pip install --no-deps -e ./verl -e .

python -m examples.ascendc_operator.prepare_dataset \
  "$DATASET_ROOT/rl-seed-task" "$POLAR_ROOT" "$RUN_DIR" \
  --operators Gelu AddCustom --sdk-root "$ASC_DEVKIT_SNAPSHOT"

# 先配置并启动独立判题控制器，完成所选任务原生验收，再填写 training.json。
python -m examples.ascendc_operator.launch preflight "$RUN_DIR/training.json"
python -m examples.ascendc_operator.launch train "$RUN_DIR/training.json"
```

新镜像需要同时检查 [vLLM 固定通信端口补丁](patches/vllm-port.patch)。完整配置要求及 train/resume 命令见部署指南。

## 已完成的多算子试训

| 项目 | 结果 |
|---|---|
| 执行配置 | Qwen 27B，12 NPU，TP4 / CP4，256K，原生 cannbot skills |
| 训练更新 | 2026-12-02 完成 8/8 步；最后一步训练 reward 0.562388 |
| 实际覆盖 | 23 种算子，96 条尝试，88 条完成终判 |
| 全用例通过 | 35/88 已完成轨迹；最后一步 7/12 |
| 截断与失败 | 53 条触及 token 上限；8 条基础设施失败单列 |
| 持久化 | 8 个完整 checkpoint 均已上传并核验 |

317 个算子可静态加载，尚未全部真卡验收。各步采样算子不同，reward 曲线不能直接证明策略能力提升；本轮没有固定验证集结果，也未验证超过 256K 的训练。新任务须完成输入/reference/ABI 与原生判题验收。验收夹具不放入策略初始 workspace。

## 导出结果与验证代码

```bash
# 只读轻量 session/final 元数据及 TensorBoard 标量，不读取 checkpoint 或逐 token 数组。
python -m uni_agent.ascendc.report "$RUN_DIR" --output "$REPORT_DIR"

# 在匹配的测试环境内，指定 POLAR_ROOT、DATASET_ROOT、TRAIN_PYTHON；可另设 TEST_DEPS。
bash scripts/validate_core.sh
```

报告同时保留“已完成轨迹”和“全部启动轨迹”两种通过率分母；无终判记录不等于仍在推理。实时指标口径见部署指南。

本项目保留上游 Apache-2.0 许可、版权及原提交历史。[精简范围与验证](docs/CORE.zh-CN.md)说明本分支保留的能力、依赖恢复及与首版的差异。
