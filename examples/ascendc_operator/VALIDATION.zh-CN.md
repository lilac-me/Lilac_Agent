# 通用 AscendC 框架验证记录

日期：2026-11-27。以下把新框架验收与既有训练结果分开，避免把静态解析、回归夹具或旧策略源码判题当作新多算子训练成绩。

## 已验证

| 层次 | 结果 | 证据 |
|---|---|---|
| 数据静态解析 | 固定提交的 317 个算子、3,671 个 workload 可加载并生成 reference；2–35 cases/任务 | `test_real_pinned_repository_renders_without_executing_references` |
| 多算子准备 | AddCustom、Addcdiv、Gelu；按算子划分 train 6 / val 3 行，保留任务/源码/输入 hash | 新 run 的 `dataset-manifest.json` |
| CPU 回归 | 60 项通过，含真实数据渲染、非 GELU 反馈修复/选优/终判、并发任务隔离、原 GELU 兼容、reward 身份校验、checkpoint 故障恢复 | 下方命令 |
| 真实训练配置 | 在 4594707 的原训练镜像成功组合 Hydra 配置；12 NPU、TP4、CP4、256K、chunk loss、activation/CPU offload | 新 run 的 `preflight-final.log` |
| 控制器断线/重启 | 远端监督进程脱离 SSH；主动终止 controller 子进程后自动恢复，两个已有平台 job ID 不变 | `controller/restart-validation.json` |
| GELU 原生验收 | 7/7 cases，reward **0.9337868656180263**；原始 Polar ladder 重算一致 | job `cj-20261127115801-72mt8`；request `1c6e23fa2ae2417fb3d932f22cf10d10` |
| AddCustom 原生验收 | 5/5 cases，reward **0.9089724837722298**；先后保留窄化/host 宏编译失败及修正版本 | job `cj-20261127123354-v5fv5`；request `8da715eb100049059cefef2fd8510ca4` |

GELU 源码来自此前策略产生的候选，SHA256 `0663a735e82e64626ed9d89c71420cb5f94485be8fb3ef27af1f3491daef6320`（完整候选包）。AddCustom 是标记为 `plumbing_fixture` 的确定性验收夹具，不能算作本次模型新生成样本。

验证命令在配套环境中运行；pytest 插件单独安装在测试目录，不修改训练依赖：

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
ASCENDC_KERNELGEN_ROOT="$DATASET_ROOT/rl-seed-task" \
PYTHONPATH="$TEST_DEPS:$UNI_ROOT:$UNI_ROOT/verl:$POLAR_ROOT/src" \
"$TRAIN_PYTHON" -m pytest -p pytest_asyncio.plugin -q \
  tests/uni_agent/tasks/test_kernelgen_dataset_on_cpu.py \
  tests/uni_agent/tasks/test_checkpoint_persistence_on_cpu.py \
  tests/uni_agent/tasks/test_ascendc_deployment_on_cpu.py \
  tests/uni_agent/tasks/test_managed_gelu_on_cpu.py \
  tests/uni_agent/tasks/test_ascendc_operator_on_cpu.py
```

新 run 为 `/mlx_devbox/users/guoxinjie/playground/uni-agent-env/runs/kernelgen-general-1127`；控制机为 SWE DevBox 153161；训练配置预检在 worker 4594707。判题使用独立平台 NPU 作业，不运行于 12 张训练卡中。

## 既有真实训练基线

此前完整工程 GELU 训练已经在同一 12 NPU / 256K / CP4 后端完成 8 个 optimizer step，94/96 条有效轨迹；逐步 reward、真实 7-case 全通过率和 TensorBoard 保持原记录。step 7/8 的 actor/optimizer、data loader、TransferQueue checkpoint 已上传并核验。

旧 run：`/mlx_devbox/users/guoxinjie/playground/uni-agent-env/runs/t2a-pytorch-gelu-4594707-reward-signal-replay`。该结果证明训练后端和完整 GELU 链路已有实跑依据，不证明本次 317 个算子都跑过，也不证明新默认的按需 skills/8K 单次输出配置已完成另一组 8 步实验。

## 正式训练前仍需逐任务验收

- 317 个算子已静态适配；尚未逐一运行全部 reference、编译产物、dtype/shape 和性能测试。Addcdiv 当前只有静态准备与配置预检。
- SFT/Agent 大文件尚未拉取 Git LFS 实体；reader 的 schema/LFS/压缩格式支持不代表全部真实 SFT 语料已遍历。
- 当前没有启动新的多算子 8 步 optimizer 实验。`require_all_tasks_qualified=true` 会阻止未验收的任务直接进入正式训练。
- 通用 checkpoint uploader 的断点重传、空 TransferQueue、保留策略删除竞争由故障注入测试覆盖；完整模型 checkpoint 的持久化依据是既有 GELU step 7/8，不把新 mock 测试冒充新的 27B 恢复训练。
- 远端控制器已不依赖 Mac；平台抢占、控制机重启或个人 CLI 身份失效仍需要站点监督与可续期认证。状态会保留，不会将基础设施故障转换成算子低分。
