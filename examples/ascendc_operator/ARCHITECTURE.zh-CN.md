# Uni-Agent AscendC Agentic RL 架构

## 责任划分

```mermaid
flowchart TD
  D[KernelGen definition + workloads] --> P[任务适配与冻结 manifest]
  P --> T[train / val parquet]
  T --> R[Uni-Agent episode runner]
  S[cannbot skills + Polar role + CANN docs] --> R
  R <--> G[Uni-Agent Gateway：tokens / masks / logprobs]
  G <--> V[vLLM TP4 推理]
  R --> Q[持久共享判题队列]
  Q --> C[远端独立控制器 + 创建/释放 ledger]
  C --> J[平台顶层 NPU 作业：Polar T2A]
  J --> B[编译 → 精度 → 性能]
  B --> F[源码身份 + native metrics + skills 路由]
  F --> R
  R --> K[保留最优源码 → 新作业独立终判]
  K --> L[Polar correctness_banded reward]
  L --> U[verl GRPO / VeOmni FSDP2 update]
  U --> V
  U --> H[逐步 checkpoint + HDFS 原子发布]
  L --> M[训练步 TensorBoard + live episode 指标]
```

Uni-Agent 拥有策略采样轨迹、工具调用链和训练数据。Polar 的 T2A 脚本及 reward 实现拥有编译、精度和性能判题规则；站点控制器负责把这些规则放进独立资源作业。当前部署路径直接复用 Polar 的原生运行时，无需为了判题再套一层 Docker-in-Docker，也不要求训练容器拥有 Docker daemon。

实际部署由 12 张训练 NPU、一个持久 CPU 控制机和最多 4 个独立单卡判题作业组成。控制器通过平台申请独立资源；训练 worker 上未分配给 Ray 的卡不会自动成为 Polar 资源。各组件的依赖与启动顺序见[交接说明](../../docs/HANDOFF.zh-CN.md)。

## 数据契约

`uni_agent/ascendc/dataset.py` 提供纯解析 catalog。`load_task` 不执行 Python reference；任务 SHA256 绑定定义、全部 workloads、测试数量和来源。`assets.py` 生成保留原调用语义的 `Model` 及 `get_input_groups`。实际 tensor/scalar/list/custom 输入在判题作业内通过原始 generator 产生，不在训练 driver 上导入执行数据集代码。

每条在线训练行的 metadata 包含：`task_id`、`task_sha256`、`op_name`、`cases_total`、`workload_seed`。任务目录由已冻结 manifest 解析，不能由模型传入一个任意路径。train/val 默认按 task/operator 分开；seed 划分只作为显式的单任务模式。

SFT reader 独立处理 Alpaca 和 OpenAI messages，保留工具调用结构并记录文件来源。它不计算或伪造当前策略的 rollout logprob。

## Episode 与 skills

`managed_project.run_episode` 通过 `ContextVar` 绑定每条 episode 的算子，避免并发 Add/GELU 共用全局文件名。旧 GELU 入口保持兼容，旧实验不改变语义。

可用工具是 Read、Glob、Grep、Skill、Write、Edit、SubmitProject、CheckProject、Finish。新通用任务可以修改 host/device 和必要的工程 ABI 文件（`ops.h`、`register.cpp`、`model_new_ascendc.py`）；参考模型、case 容差、构建脚手架和判题工具保持固定。Bash 仅路由已知 evaluator 命令，不在训练 worker 上执行模型生成的任意 shell。

技能说明来自 cannbot 的完整包。每次测量后，把 Polar 分类器给出的 skill 名、错误证据及下一阶段传回同一个策略会话。精度错误、API/编译错误、性能问题遵循各自原生路由，不人为固定“一律先调用某一个 skill”的顺序。按需加载减少初始 prompt，重复调用可以复用已加载说明，并保留新的诊断上下文。

单次输出 token 上限与整条 trajectory 上限分别管理。用尽轮数、生成检查、优化检查或总 token 预算，都记录截断；不把预算耗尽伪装成正常完成。已有最优源码仍会独立终判，末轮新改动也会纳入候选比较。

## 判题与隔离

队列请求由原子 rename 发布，使用 UUID 标识，绑定 candidate SHA256、task SHA256、seed 和 phase。控制器在提交前校验完整 tar 成员：禁止路径逃逸、符号链接、重复成员、未授权文件和参考基准替换。只有声明的实现文件可变化。

每个判断在新的平台顶层 NPU 作业中执行。控制器不把自己的 ByteCloud 凭据、训练权重或 optimizer 状态打进 source/support 包。原生流水线的 AST/实现检查继续启用。该路径保留平台提供的 pod/作业隔离；若接入新的多租户平台，还需由该平台落实网络、挂载与权限边界，不能仅凭进程目录隔离声称任意代码安全。

判题返回值同时校验：源码 hash、task hash、seed、workload 总数、case_oks 与计数一致性、原始 metrics 和重算的 ladder reward。编译/精度失败是可学习结果；身份不一致、设备不可用、输入加载失败、取回报告失败是基础设施错误，不能伪装成低分样本。

候选测量与最终训练 reward 分离。训练使用保留的最佳源码在独立新作业中的终判；相同源码的中间反馈可复用缓存，最终测量不能用缓存代替。

## 控制器恢复

状态机核心为：

`pending → creation-started → platform.json → dispatched → native result → released.json`

- 创建请求前先记录意图，创建应答丢失时根据唯一 name 和资源归属寻找已创建作业。
- result 已返回但平台未确认结束，仍占用并发配额。
- 控制器重启重接原 job，不重新申请同一 request。
- 认证/传输中断保留状态；取消及过期请求只停止其归属已经核验的独立作业。
- 监督进程驻留远端。笔记本休眠或 SSH 断开不影响控制器；平台资源回收和控制机故障仍需要持久状态与重新调度恢复。

## 训练与存储

正式入口 `launch.py` 渲染密集 Qwen/Ascend 配置，显式选用普通 `GatewayAgentFramework`。FSDP2 CPU offload、activation offload、GDN AscendC、Ulysses CP4 和 chunk loss 沿用之前实际跑完 8 步的优化路径。预检按 GDN head 数判断 CP 合法性，不把“有 12 张卡”误当作可以设置 CP12。

训练配置和源代码版本记录写入 deployment 目录。checkpoint 保存 actor/optimizer、data loader 和 TransferQueue；异步上传器保留逐文件回执，重试时复用已经确认的文件，只在完整校验后发布最新恢复点。本分支保留普通 checkpoint 恢复；早期初始策略 batch replay 工具留在完整首版，不属于正式入口。

## 指标解释

训练 reward adapter 每步向 verl 发送梯度更新对应的统计。独立 live 汇总用于观察长 rollout 中的队列、判题失败和已完成 episode；它的横轴是 episode 数。单个 case 通过比例与整算子全通过比例分开统计；基础设施失败独立展示，不补零、不藏进正确率分母。

`all_cases_passed_rate` 的分母是所有完成终判的轨迹，包含编译失败；`case_pass_rate` 只统计存在设备测量的轨迹。旧兼容字段 `all_cases_passed` 使用设备测量分母。无终判记录统一称 `unfinalized_episodes`，不能据此判断 agent 正在运行。`token_limit_rate` 单列上下文耗尽，`truncation_rate` 同时包含生成、优化及轮数预算耗尽。

`python -m uni_agent.ascendc.report` 按 session ID 联结最终判题、训练步和 TensorBoard reward，分别输出启动数、完成数和通过率；忽略训练器的 padding，拒绝重复步归属及终判身份错配，不读取模型张量或逐 token 数组。
