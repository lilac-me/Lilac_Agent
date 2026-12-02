# AscendC Agentic RL 部署与训练指南

本入口在 Uni-Agent 中完成 PyTorch → AscendC 工程生成、cannbot skills 调用、编译/真卡反馈迭代、最优源码保留和 GRPO 更新。模型推理及训练由 Uni-Agent/verl 管理；判题沿用 Polar T2A 执行器和 `correctness_banded` ladder reward，运行在独立平台作业中，不在训练容器里启动 Docker。

## 1. 机器与软件

先填写站点路径。下面均为示例，模型和训练 Python 必须来自匹配的镜像环境：

```bash
export UNI_ROOT=/shared/Lilac_Agent
export POLAR_ROOT=/shared/polar
export DATASET_ROOT=/shared/ascendc-kernelgen-data
export RUN_DIR=/shared/ascendc/runs/multitask-001
export SITE_DIR=/shared/ascendc/site
export ASC_DEVKIT_SNAPSHOT=/shared/asc-devkit
export TRAIN_PYTHON=/shared/env/bin/python
mkdir -p "$SITE_DIR"
# 后续 python/ray 命令使用同一训练环境。
export PATH="$(dirname "$TRAIN_PYTHON"):$PATH"
```

准备两种执行角色：

- 训练 worker：已验证的 Qwen 27B Ascend 环境，12 张训练 NPU，TP4 推理、CP4 训练。
- 持久 CPU 控制机：可访问相同共享目录，运行控制器和远端平台 CLI；判题作业按需申请独立 910B2，最多并发 4 卡，每个作业 1 卡。平台作业本身就是独立执行边界。

当前验证环境沿用 CANN 9.1、vLLM 0.23 系列镜像与已有 VeOmni/FSDP2/GDN 适配。不要在该镜像上直接升级整套训练依赖。在 `core/ascendc` checkout 内先运行 `python3 scripts/bootstrap_verl.py`，恢复固定提交及必要补丁，再在原生环境安装：`uv pip install --no-deps -e ./verl -e .`。正式部署时以 `deployment/<job>/environment-lock.json` 的实际版本、Git HEAD、diff hash 和未跟踪源码 hash 为准。

离线站点可用 `python3 scripts/bootstrap_verl.py --source /path/to/verl-git-mirror`，镜像必须包含锁定提交。`--check` 只做校验；正式训练入口也会检查 SHA、补丁及修改文件。已有不同版本或个人修改时明确失败，不执行 reset/覆盖。`upstream.lock.json` 固定的是源码，镜像中的 torch/CANN/VeOmni 仍须符合下述环境要求。

本次实际基础镜像为 `hub.byted.org/base/adsinfra_rl:5193d2c0417dacd84eb0629d45da59d1`。训练 worker 核验版本：torch `2.10.0+cpu`（搭配 torch-npu `2.10.0.post4`）、vLLM `0.23.1.dev0+g0fc695fc6.d20260821.empty`、vllm-ascend `0.23.0`、VeOmni `0.1.11`、transformers `5.9.0`、Ray `2.60.0`、TransferQueue `0.1.9`。VeOmni 的 Qwen/GDN 源码由镜像提供，不能用同版本普通 PyPI 包替代。本仓库 `patches/vllm-port.patch` 包含 vLLM executor 固定通信端口补丁，需与 `verl` 的端口分配修改一并使用。

Polar 也需要固定源码，而不是直接取 main：

```bash
git clone https://github.com/BryanChen408/ProRL-Agent-Server.git "$POLAR_ROOT"
git -C "$POLAR_ROOT" checkout e57fa7022c61045065cfb49a3cc3d48df1022f3a
```

镜像中的 vLLM 可能位于 `/home/tiger/vllm`。先用训练 Python 检查 `vllm.__file__` 与版本；如需源码路径，在站点初始化脚本中将它加入 `PYTHONPATH`，并填写训练配置的 `environment.PYTHONPATH`。此值须同时包含 `$UNI_ROOT`、`$UNI_ROOT/verl`、`$POLAR_ROOT/src` 和实际 vLLM 路径（JSON 中填写展开后的绝对路径）。通过 `source_env` 加载匹配的 CANN、ATB 和融合算子动态库环境。

站点需要提供：

- `UNI_ROOT`、`POLAR_ROOT`、`DATASET_ROOT`、训练 Python、模型、共享运行目录。
- 可用的 Ray 集群及训练设备映射；新建集群时在启动前设置 `ASCEND_RT_VISIBLE_DEVICES`，并注册对应数量的 `NPU` 资源。
- 已授权的独立判题 job template，包含 CANN/torch_npu 镜像和允许的资源池。
- 远端 CLI 或服务账号身份；凭据留在控制机的官方认证设施里，不写入数据集、配置包或模型可见目录。
- 平台分配的 `RH2_CHECKPOINT_HDFS`。正式训练会检查持久化目的地是否存在。

当前实现提供算力银行适配器。别的调度平台可以替换 `platform/platform_cli.py` 的 argv 协议，保留队列、身份校验和判题回传协议。

启动新 Ray head 前确认该 worker 没有其他训练占用。以下示例用于已完成站点环境初始化的单机 12 卡池；现有集群应复用并核对设备映射：

```bash
export ASCEND_RT_VISIBLE_DEVICES=4,5,6,7,8,9,10,11,12,13,14,15
export RAY_AUTH_MODE=token
node_ip="$("$TRAIN_PYTHON" -c 'from ray.util import get_node_ip_address; print(get_node_ip_address().strip("[]"))')"
dashboard_host=127.0.0.1
[[ "$node_ip" != *:* ]] || dashboard_host=::1
export NO_PROXY="127.0.0.1,localhost,::1,$node_ip${NO_PROXY:+,$NO_PROXY}"
export no_proxy="$NO_PROXY"
ray start --head --node-ip-address="$node_ip" --port=18464 \
  --dashboard-host="$dashboard_host" --dashboard-port=18465 \
  --min-worker-port=23100 --max-worker-port=23999 --ray-client-server-port=18466 \
  --resources='{"NPU":12}' --temp-dir=/tmp/lilac-ray --disable-usage-stats
```

`resources.ray_address` 对应 `http://127.0.0.1:18465` 或 IPv6 的 `http://[::1]:18465`。端口与临时目录由站点分配，勿与现有集群冲突；`ray` 命令须来自同一个训练 Python 环境。

## 2. 数据选择

数据源是 [Ascend/ascendc-kernelgen-data](https://gitcode.com/Ascend/ascendc-kernelgen-data/tree/master/dataset)，本次固定提交为 `902a00e7c9492c15f4f8378017b57674fe6e8573`。

| 路径 | 内容 | 入口 |
|---|---|---|
| `rl-seed-task/` | 317 个算子、3,671 个 workload；每个任务含 PyTorch reference 和精度标准 | 在线 Agentic RL |
| `dataset/dataset/` | Alpaca instruction/input/output 等 SFT 数据 | 独立 SFT reader |
| `dataset/agent_dataset/*.jsonl.zst` | OpenAI messages 格式的已有 Agent 轨迹 | 独立 Agent SFT reader |

在线 RL 只把参考任务及测试规格交给策略，不读取 `solution.json`、SFT output 或已有 assistant/tool 轨迹作为当前策略的 rollout。已有轨迹不能直接冒充带当前策略 logprob 的 GRPO 样本。

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://gitcode.com/Ascend/ascendc-kernelgen-data.git "$DATASET_ROOT"
git -C "$DATASET_ROOT" checkout 902a00e7c9492c15f4f8378017b57674fe6e8573
python -m uni_agent.ascendc.dataset "$DATASET_ROOT/rl-seed-task" catalog.json
```

SFT 文件使用 Git LFS。需要 SFT 时只拉所选文件，再转换；reader 遇到 LFS 指针会报错，不会把指针当作一条样本。

```bash
git -C "$DATASET_ROOT" lfs pull --include 'dataset/agent_dataset/train-00000.jsonl.zst'
python -m uni_agent.ascendc.sft "$DATASET_ROOT/dataset/agent_dataset/train-00000.jsonl.zst" \
  --format agent --output agent-sft.jsonl
# Alpaca 文件使用 --format alpaca。zstd reader 需要 zstandard。
```

## 3. 准备多算子训练数据与 skills

在共享目录创建一个新运行目录。默认按算子划分 train/val，避免同一个算子的不同 seed 同时出现在两边。

固定的 Polar 提交需要 `patches/polar-optional-scalars.patch` 才能生成包含可选标量的工程（例如 Rfft1D 的 `n=None`）。在数据准备前运行 `git -C "$POLAR_ROOT" apply --check "$UNI_ROOT/patches/polar-optional-scalars.patch"`，检查成功后以同样路径运行 `git apply`；若已应用则用 `git apply --reverse --check` 确认，不重复应用。补丁使 None 与真实标量用例合并为可选标量 schema，不把它误判为 Tensor。

```bash
cd "$UNI_ROOT"
python -m examples.ascendc_operator.prepare_dataset \
  "$DATASET_ROOT/rl-seed-task" "$POLAR_ROOT" "$RUN_DIR" \
  --operators Gelu AddCustom --seeds 4 \
  --sdk-root "$ASC_DEVKIT_SNAPSHOT"
```

不传 `--operators` 会准备所有任务。正式大规模训练前，应先对所选任务做输入/参考实现和沙箱容量验收；317 个任务静态可加载，不等于 317 个算子全部通过真卡执行验收。外部 safetensors 输入需要额外的站点资产适配，当前会明确拒绝，避免用随机输入替代。

仅做单算子实验时显式传 `--split-by seed`；这只是不同输入 seed 的验证，不是未见算子泛化评估。

准备阶段会：

1. 保留 reference、workload UUID、容差、输入类型和任务哈希。
2. 为多输入、标量、可选输入、tensor list、自定义 generator 生成 Polar reference 适配器；实际输入仍由原 `npu_kernelbench.gen_inputs` 在判题作业中生成。
3. 按真实函数参数绑定 PyTorch 调用；处理数据集的 camelCase 参数和已明确的命名差异，避免位置参数错位。
4. 使用 Polar 的工程骨架、原角色说明和 12 个原生 cannbot skills。每个 episode 可调用 `Skill`，并根据 Polar 返回的错误类型继续调用相关 skills。
5. 生成 `train.parquet`、`val.parquet`、`dataset-manifest.json`、不可修改的参考文件和每任务 workspace。

`--skill-bundle` 可覆盖指定技能包，沿用 `python -m uni_agent.skills` 导出的版本化目录。默认保留 `tilelang2ascend-translator`，它是当前 Polar/cannbot T2A 工作流中的实际 skill 名。不要只提供名字而漏掉它的 references、templates 和 workflows。

`--sdk-root` 指向与镜像匹配的 CANN 文档快照，需要 `docs/api`、`include`、`examples`、`impl`。模型通过受限的 Read/Glob/Grep 按需访问。

## 4. 启动独立 Polar 判题控制器

在持久控制机上执行，环境不依赖个人笔记本的 SSH 隧道。

```bash
python "$UNI_ROOT/examples/ascendc_operator/platform/prepare_support.py" \
  "$POLAR_ROOT" "$DATASET_ROOT" "$SITE_DIR/support.tar.xz"
cp "$UNI_ROOT/examples/ascendc_operator/platform/site.example.json" "$SITE_DIR/site.json"
```

修改 `site.json`：把 `bl_id`/`bu_id` 的 `null` 替换为本账号已授权的资源归属，并填写机房、模板绝对路径和 `support.tar.xz` 路径。归属必须与模板一致；控制器只停止自己以 request UUID 命名的作业。

如果控制机已有可登录任务容器的托管 SSH 身份，但 Merlin CLI 未自动选中，可在 `site.json` 配置 `ssh_identity`（现有私钥绝对路径）和 `ssh_known_hosts`（控制机独享的主机记录文件）。适配器仅让官方 CLI 的 SSH 子进程引用该文件；不复制或输出私钥。新平台 pod 首次记录主机键，后续键变化会拒绝连接。部署时必须实际验证一次 `execute-script`，仅能查询/创建平台作业不代表执行连接已授权。

```bash
export PYTHONPATH="$UNI_ROOT"
export UNI_AGENT_PLATFORM_CONFIG="$SITE_DIR/site.json"
export MERLIN_CLI="/path/to/merlin-cli"
export ADCLI="/path/to/adcli"
# 使用该控制机已经授权的 Merlin 身份换取临时调用凭据：
export UNI_AGENT_USE_MERLIN_AUTH=1
python "$UNI_ROOT/examples/ascendc_operator/platform/supervise.py" start "$RUN_DIR"
python "$UNI_ROOT/examples/ascendc_operator/platform/supervise.py" status "$RUN_DIR"
```

需要把 Node 放在控制器 PATH 中。已核验的算力银行 npm 包是 `@bytedance-dev/adcli@1.27.0`，不是同名别名所属的 `@bytedance-dev/ad-cli` 广告测试工具。

监督进程脱离 SSH session，进程异常退出时恢复同一批 pending 请求。任务 ledger 在共享目录中；失去创建响应时按唯一作业名核对，不立即再申请一台。取消和释放都校验资源归属；已返回结果但未确认释放的作业仍占用并发额度。

控制器即使空闲也会每分钟检查一次平台身份，`train` 要求最近两分钟内的认证检查成功；只有心跳存活不能通过门禁。`controller/auth-required.json` 表示远端身份需要续期。正式长作业优先使用平台提供的可续期服务身份；个人临时授权过期时控制器保留队列和作业身份，不制造零 reward。控制机本身重启后，由站点 systemd/容器监督重新执行同一 `supervise.py ... run` 命令；共享状态负责恢复。

停止接收新请求并排空已受理作业：

```bash
python "$UNI_ROOT/examples/ascendc_operator/platform/supervise.py" stop "$RUN_DIR"
```

## 5. 验收、预检、训练

先完成真实编译与设备执行、reward 一致性检查。验收可以使用可追溯的旧策略源码或明确标记的回归夹具；这类夹具只证明执行通路，不能当作新策略学习效果。`acceptance.json` 必须绑定当前 dataset manifest，并保存原始 request、候选源码哈希、native job ID、实际用例统计和 Polar reward。基础设施故障不能通过验收。

```bash
python -m examples.ascendc_operator.acceptance submit "$RUN_DIR" \
  --operator Gelu --source-project "$KNOWN_SOURCE_PROJECT" --source-kind previous_policy
# 对其他所选算子同样提交，控制器完成真卡判题后：
python -m examples.ascendc_operator.acceptance collect "$RUN_DIR"
```

`KNOWN_SOURCE_PROJECT` 包含 `Gelu/kernel/op_host/Gelu.cpp` 等原始工程路径；工具只带入允许修改的实现文件，reference 始终从冻结任务取。默认要求所有所选算子完成原生判题覆盖。探索性实验可显式设置 `require_all_tasks_qualified=false`，但仍须至少完成一条真实 reward 通路验收，且未验收的任务不能宣称已经适配成功。

复制 `train.example.json` 并填写绝对路径和站点环境。关键默认值如下：

| 项目 | 默认值/规则 |
|---|---|
| 模型 | 当前环境的 Qwen3.8-27B 权重；实际架构由 config.json 验证 |
| 训练拓扑 | 12 NPU、CP4；GDN key/value heads 必须分别能被 CP 整除 |
| 推理 | 3 个 TP4 副本、每副本最多 4 条序列 |
| 轨迹窗口 | 32K prompt + 224K response，共 256K |
| 单次生成 | 8K；与总轨迹窗口分开计数，可继续工具迭代 |
| skills | 按需加载；重复调用返回路由上下文，可 Read 重读具体段落 |
| 任务预算 | 40 次生成检查、正确后 4 次优化检查、120 轮；耗尽标记截断 |
| 优化器 | 沿用已验证的 GRPO/dense VeOmni recipe；配置经 Hydra 展开后可审阅 |
| 显存 | GDN AscendC、Ulysses CP4、chunked logits/loss、FSDP2 CPU offload、activation offload |
| checkpoint | 每步保存；异步持久化 actor/optimizer、data 和 TransferQueue |

```bash
python -m examples.ascendc_operator.launch preflight "$RUN_DIR/training.json"
python -m examples.ascendc_operator.launch train "$RUN_DIR/training.json"
```

`preflight` 真正组合 Hydra 配置，不启动训练；记录配置和环境版本。`train` 还检查控制器心跳、认证状态、验收记录、Ray 可用 NPU 和实际设备映射。已存在的 Ray job ID 或非空 checkpoint 目录不能被当作新实验覆盖。

正式训练使用 `GatewayAgentFramework`。特殊的初始 batch replay 不在这个入口启用。新实验需要新的 `job_id`、运行目录及 checkpoint 目录；配置变更不要复用已冻结的 job ID。

当前模型配置和训练入口的已验证上限均为 262144。32K/224K 是训练容量配置，工具反馈与历史推理也会占用总上下文；不能把它理解为可生成 224K 后再额外装下任意工具文本。扩到更长窗口须对齐推理和训练端 RoPE/YaRN、Gateway 预算及序列长度，并先验证当前 CP 拓扑的显存和数值。VIME 的 300K CP8 replay 验证不是本配置的更长窗口训练证据。

## 6. 指标与排错

```bash
export REPORT_DIR=/shared/ascendc/reports/multitask-001
tensorboard --logdir "$RUN_DIR/tensorboard" --host 127.0.0.1 --port 16016
# TensorBoard 在独立终端运行；以下命令在另一个终端执行。
python -m uni_agent.ascendc.telemetry "$RUN_DIR"
python -m uni_agent.ascendc.report "$RUN_DIR" --output "$REPORT_DIR"
```

`REPORT_DIR` 是独立结果目录。report 只读取 session/final JSON、训练步目录与 TensorBoard 标量，输出 `results.md`、`metrics.json`，不加载权重或逐 token NPZ。它不修改原训练记录。

从本机访问远端 TensorBoard，可使用已有 SSH 配置：`ssh -N -L 16016:127.0.0.1:16016 <control-host>`，打开 `http://127.0.0.1:16016/`。页面连不上时先查转发和服务；页面中断不代表训练停止。

训练步上的 reward 为 `critic/rewards/mean`。自定义 reward adapter 同步输出 `compile_ok`、`case_pass_rate`、`all_cases_passed`、`speedup_vs_torch`、`skill_read_count`、`truncated`、`judge_seconds`、`episode_seconds`。具体前缀沿用当前 verl logger 的 extra reward metric 命名。

`tensorboard/live_episodes` 在长 rollout 过程中持续刷新，横轴是已完成 episode 数，不是 optimizer step。`live-metrics.json` 同时报告排队数和基础设施失败数。case 通过率和整个算子全通过率是两个指标，不能混用；缺失判题不填零。

| 实时字段 | 含义 |
| --- | --- |
| `finalized_episodes` / `unfinalized_episodes` | 有 / 无终判记录；无终判包含失败和未完成任务，不是活跃进程数 |
| `device_measured_episodes` | 有真实设备用例计数的完成轨迹数 |
| `all_cases_passed_rate` | 全用例通过轨迹 / 全部完成轨迹，包含有终判的编译失败 |
| `all_cases_passed` | 旧兼容字段：全用例通过轨迹 / 有设备测量的轨迹，不能与上一项混读 |
| `case_pass_rate` | 有设备测量轨迹的逐轨迹用例通过率均值 |
| `token_limit_rate` / `truncation_rate` | 总窗口耗尽比例 / 所有预算截断比例，均以完成轨迹为分母 |

0.2.0 删除了误导性的 `active_episodes` 名称，改用 `unfinalized_episodes`。任务是否运行以 Ray 状态为准；旧 event 文件里的历史字段不会被删除。编译失败时 `cases_passed` 可能为空，此时不参加设备通过率计算，也不会使监控崩溃。

同一 event 目录中的 `live_candidates/*` 在每次新源码判题后更新编译率、case 通过率和候选 reward，横轴是实际完成的候选判题数；缓存命中不重复计数。这样即使一个长 episode 尚未终判，也能看到编译/修复进展。训练步指标、候选过程指标与 episode 终判指标分别解释。

定位文件：

- `managed-episodes/<id>/`：模型工具调用、skill 调用及指令 hash、每次反馈、保留的最佳源码、最终独立 judgment、截断原因。
- `managed-queue/<uuid>/`：请求、源码包、判题结果/基础设施错误、取消标记。
- `controller/jobs/<uuid>/`：创建意图、平台 job ID、取回的原生编译/精度/性能报告、释放确认。
- `deployment/<job>/`：冻结配置、环境版本、启动脚本、monitor 日志。
- `checkpoint-persistence/<job>/status.json`：正在上传的 step、逐文件传输回执、持久化完成记录。

## 7. 断点恢复

优先使用已原子发布的 HDFS `global_step_N`。下载到新的 checkpoint 恢复目录，保留 `uni-agent-checkpoint-manifest.json`；恢复入口会检查文件大小和 SHA256。保持模型、数据、任务/skills、并行拓扑及优化器配置一致，使用新的 job ID，`steps` 填目标累计步数。

```bash
# 使用站点 hdfs 客户端把已发布的完整 global_step_N 下载到本机/共享盘。
python -m examples.ascendc_operator.launch resume "$RUN_DIR/resume-training.json" \
  --checkpoint "$RESTORED_GLOBAL_STEP"
```

这会设置 `resume_mode=resume_path`，恢复 actor/optimizer、数据加载器和 TransferQueue。仅 actor 权重不是完整训练恢复点；预更新 first-batch replay 也不能代替已有 optimizer step 的恢复。

上传器以训练器的 completed-step 标记为准，冻结文件硬链接防止训练器保留策略删除尚未上传的文件；只重传未确认文件。上传完成后校验 manifest 与远端数量，原子发布目录和 latest 指针。后台上传期间产生的新末步会重新扫描，避免训练结束时漏备份。临时冻结文件可能延长本地 checkpoint 占用，需预留磁盘容量。

## 8. 验证边界

本次交付的验证结果见 `VALIDATION.zh-CN.md`。当前多算子 8 步试训已完成，逐步统计见[结果报告](../../docs/ascendc/KERNELGEN-8STEPS.zh-CN.md)。旧 GELU 实验保留原轨迹、TensorBoard 与 checkpoint，独立验收夹具不混入新策略的训练成绩。

新算子正式训练前至少验证一次：原始输入能生成、reference 能运行、工程 ABI/返回结构正确、独立编译及设备反馈能回传。通用加载器处理数据结构，不能保证所有算子天然适配每一种 CANN 镜像或都能被模型写对。
