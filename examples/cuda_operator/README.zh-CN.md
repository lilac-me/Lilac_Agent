# NPU 训练 + L20 / H20 CUDA C++ 判题（实验分支）

分支：`feat/npu-l20-judge`，从 `lilac-core-v0.2.0` 扩展。策略推理、GRPO/FSDP2 更新、GDN CP、chunk loss 和 checkpoint 继续运行在 NPU；独立 L20 或 H20 作业只接收任务参考及候选源码，编译 PyTorch CUDA 扩展并返回结果。

**已完成 H20 四卡确定性 GELU 夹具验收：28/28，真实 reward 通过 Uni-Agent 适配器校验；[完整记录](../../docs/ascendc/H20-CUDA-SMOKE.zh-CN.md)。尚未完成 L20 真卡验收、模型生成迭代或异构 RL update。** CPU 测试不会产生冒充 GPU 测量的成绩。此前 AscendC 的 8 步结果也不作为 CUDA 后端的验证证据。

```mermaid
flowchart LR
  N[NPU: vLLM + Uni-Agent] -->|源码包和任务身份| Q[共享队列 / CPU 控制器]
  Q -->|平台顶层作业| G[L20 / H20: CUDA 编译 / 正确性 / 性能]
  G -->|原始指标 / 诊断 / 源码哈希| Q
  Q -->|ladder reward + GPU skills 路由| N
  N --> U[NPU: verl / FSDP2 更新]
  U --> N
```

## 本版接口

- 任务准备：`--backend cuda_cpp`；必须显式选择算子。manifest、请求和最终结果绑定 `cuda_cpp` / 指定的 `NVIDIA L20` 或 `NVIDIA H20`，拒绝混入 AscendC 或其他设备结果。
- 模型生成：`<Op>/binding.cpp` 和 `<Op>/kernel.cu`，导出 `forward(*inputs)`。模型可调整参数签名，涵盖任务声明的 tensor、scalar、optional、tensor list；只有这两个源文件可变。
- 技能：内置 `cuda-kernel-generation`、`cuda-debugging`、`cuda-performance`，使用原有按需 Skill/Read 工具与反馈路由；它们是本版新增 GPU 指令，不是 cannbot AscendC 技能的重命名。可用 `--skill-bundle` 注入版本化覆盖包。
- 数据：复用锁定 KernelGen 的 CPU 输入生成与 dtype 容差比较。支持包给生成器的 `torch.npu` 种子探测加存在性判断，并移除 evaluator 包入口对 NPU profiler 的提前导入；输入生成规则和 correctness 实现保持不变，保留原文件及补丁摘要。NPU 专用 reference 显式拒绝，外部 safetensors 仍需站点适配。
- 判题：新鲜独立单卡平台作业，核实实际设备名称、CUDA 运算、nvcc、ninja、C++ 编译器。编译用 `cpp_extension.load`，输入与 reference 独立拷贝，正确性重复两次并检查输入未变；warmup 和计时调用后也在计时区外复核输出及输入，拒绝只在 benchmark 阶段返回错误结果。
- 性能：同一张已绑定 GPU 上测 PyTorch reference 和候选；5 次 warmup、20 次同步墙钟计时取中位数，排除编译和输入克隆；全部用例正确后用逐 case speedup 几何均值交给原 Polar `correctness_banded`。这是本版明确的 benchmark 协议，不能与 Ascend 历史速度横比。
- 基础设施与输入/reference 失败不产生训练分数；没有完整判题的进程崩溃/超时按待诊断基础设施错误处理。编译失败及数值错误仍由原 Polar 规则打分。最佳候选由新作业独立终判。

## 环境与部署

```bash
git clone --branch feat/npu-l20-judge --single-branch https://github.com/lilac-me/Lilac_Agent.git
cd Lilac_Agent
python3 scripts/bootstrap_verl.py
```

CPU 控制机与 NPU 训练 worker 访问同一运行目录。L20 作业通过控制器上传的源码和支持包执行，**不挂载模型权重、optimizer、控制机凭据或训练共享盘**。L20 硬件本身不提供沙箱；平台须提供隔离容器/作业、资源限额和网络边界。源码规则检查只拦截常见违规，不能证明任意 C++ 安全或完全防止 reward hacking。

NPU 侧按[现有部署指南](../ascendc_operator/DEPLOYMENT.zh-CN.md)安装。L20 镜像需要 Python 3.11、CUDA 版 PyTorch 2.10、与之匹配且支持 L20 的 CUDA toolkit/nvcc、C++ 编译器、ninja、pydantic 2；所有判题依赖预装，不在作业中联网安装。还需验证 KernelGen 数据模块的依赖可导入。H20 实测兼容栈另见上述验收记录（Python3.12 / torch2.9.1 / CUDA13.1）；L20 镜像和驱动仍待验收。扩展构建 API 与工具链要求依据 [PyTorch 2.10 文档](https://docs.pytorch.org/docs/2.10/cpp_extension.html)。

设置独立的运行和站点路径，例如：

```bash
export RUN_DIR=/shared/cuda/runs/gelu-001
export SITE_DIR=/shared/cuda/site
export JUDGE_DEVICE="NVIDIA H20"  # 也可选择 NVIDIA L20；同一次运行保持一致
mkdir -p "$SITE_DIR"
# UNI_ROOT / POLAR_ROOT / DATASET_ROOT / TRAIN_PYTHON 沿用现有配置。
cd "$UNI_ROOT"
"$TRAIN_PYTHON" -m examples.ascendc_operator.prepare_dataset \
  "$DATASET_ROOT/rl-seed-task" "$POLAR_ROOT" "$RUN_DIR" \
  --backend cuda_cpp --judge-device "$JUDGE_DEVICE" --operators Gelu --split-by seed
PYTHONPATH="$UNI_ROOT" "$TRAIN_PYTHON" examples/ascendc_operator/platform/prepare_support.py \
  "$POLAR_ROOT" "$DATASET_ROOT" "$SITE_DIR/support.tar.xz" --backend cuda_cpp --judge-device "$JUDGE_DEVICE"
cp examples/cuda_operator/site.example.json "$SITE_DIR/site.json"
cp examples/cuda_operator/train.example.json "$RUN_DIR/training.json"
```

将 `site.json.expected_device` 和 `training.json.judge.device` 设置为同一个 `JUDGE_DEVICE`。填写 `site.json` 的授权资源归属和**已批准的对应 GPU job template**，以及 training.json 的路径、NPU 设备、job ID、Ray 地址和 checkpoint 配置。GPU 模板需选择实际 L20 / H20 资源池与 CUDA 镜像；控制器保留模板的 CPU/RAM 配额，每个判题任务只申请 1 张目标 GPU，最多并发 4 张。`expected_device` 仅做验收，不会把 NPU 模板自动转换为 GPU 模板。支持包必须与旁边的 `.manifest.json` 对应。

启动控制器沿用已有监督入口与官方 CLI 身份，独立 `RUN_DIR` 不与历史 AscendC 实验混用：

```bash
export UNI_AGENT_PLATFORM_CONFIG="$SITE_DIR/site.json"
export UNI_AGENT_USE_MERLIN_AUTH=1
# 同时配置已授权的 MERLIN_CLI、ADCLI 及 Node PATH。
"$TRAIN_PYTHON" examples/ascendc_operator/platform/supervise.py start "$RUN_DIR"
"$TRAIN_PYTHON" -m examples.ascendc_operator.acceptance submit "$RUN_DIR" \
  --operator Gelu --source-project "$UNI_ROOT/examples/cuda_operator/fixtures" \
  --source-kind plumbing_fixture
# 等平台真实编译/执行完成后收集；待处理和基础设施错误都不会通过。
"$TRAIN_PYTHON" -m examples.ascendc_operator.acceptance collect "$RUN_DIR"
```

GELU 夹具为确定性的 exact-erf 实现，覆盖连续 FP32/FP16/BF16 输入，仅用于部署验收；不进入模型初始 workspace，也不计为模型生成成果。该夹具已在 H20 上编译并通过全部用例；L20 尚未实跑。

完成真卡验收后使用原 NPU 训练入口：

```bash
"$TRAIN_PYTHON" -m examples.ascendc_operator.launch preflight "$RUN_DIR/training.json"
"$TRAIN_PYTHON" -m examples.ascendc_operator.launch train "$RUN_DIR/training.json"
"$TRAIN_PYTHON" -m uni_agent.ascendc.report "$RUN_DIR" --output "$RUN_DIR/report"
```

默认仍要求所选任务全部完成原生 reward 通路验收。训练器校验配置与 manifest 的 judge backend/device 一致；GPU 结果由训练侧重新核对 task/source/seed、用例数、设备身份和 Polar reward。不增加 NPU/GPU 梯度通信，也不在训练容器中启动 Docker。

## 第一版的后续验收

1. 合法资源模板上启动单卡 L20 作业，验证 reference 输入、夹具 nvcc 编译与全部 GELU 用例。
2. 用一条真实策略生成轨迹验证 skills → 源码 → 反馈修复 → 最优版本 → 独立终判，并检查 reward 进入 NPU 训练样本。
3. 完成一次真实 NPU update，再用固定初始权重扩展 8 步；记录真实 GPU trial/job 和每条轨迹。
4. 再扩大任务覆盖，检查特殊 dtype、stride、复杂输出、reference 兼容性和 benchmark 稳定性。当前不支持 complex 输出，输入 mutation 判为失败。

2026-12-03 的代码交付未申请新算力、未部署 GPU 沙箱、未启动新训练；后续真卡试验需单独记录。现有 AscendC 入口默认仍为 `ascendc`，其兼容性由回归验证。

## 本次代码验证（2026-12-03）

- 独立 CPU checkout、独立 Ray 测试实例：**922 passed, 6 skipped**，159.35 秒。6 项跳过均为测试环境没有 `vllm.parser.qwen3` 的可选 parser 测试；原 AscendC 回归包含在内。
- 覆盖 CUDA 数据/skills 准备、任务与设备错配拒绝、源码包限制、GPU 作业模板、原 Polar ladder reward、反馈修复和独立终判的模拟协议、NPU recipe 保留，以及锁定输入生成器的 CPU 一致性。
- 真实固定 KernelGen 的 GELU 已生成 7-case CUDA 任务，train/val 各 4 行；这是静态准备，不是 7/7 GPU 执行成绩。
- CUDA 支持包成功生成，131 个文件及摘要核验通过；wheel 包含 GPU 入口、配置、三份 skills 和两份 C++/CUDA 验收夹具。
- 打包后的 judge 在没有 GPU 的 CPU 环境返回基础设施失败、reward 为 null，未解包/执行候选。
- **尚未验证**：L20 镜像/驱动、nvcc 实际编译、GELU 真卡正确性与性能、真实模型反馈迭代和异构 RL update。

## H20 设备绑定（2026-12-07）

数据准备和支持包新增 `--judge-device "NVIDIA H20"`。同一型号贯穿任务 manifest、workspace 说明、支持包摘要、站点配置、训练 preflight 和结果校验；L20 默认值保留，跨型号结果会被拒绝。GPU skills 从 workspace 读取目标设备，不再把 H20 当作 L20 调优。性能与 reward 仅相对同一张目标卡的 PyTorch reference 计算，不能据 H20 成绩推断 L20 速度。

GPU 镜像必须用真正不安装 `torch_npu` 的冷启动验证支持包。仅在 NPU 开发机运行导入测试会掩盖上游 evaluator 包的提前导入依赖；本分支加入了禁止所有 `torch_npu` 导入的独立进程回归。
