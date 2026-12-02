# 多算子 8 步试训结果

实验时间：2026-11-30 至 2026-12-02（北京时间）。本轮使用普通 GatewayAgentFramework，由新策略在线生成完整 AscendC 工程，经独立平台 Polar 作业编译、真卡判题后进行 GRPO 更新。没有使用固定源码重放替代本轮策略 rollout。

训练配置：Qwen3.8-27B 初始权重；12 张 Ascend 910B2，TP4 / GDN Ulysses CP4、FSDP2/offload、chunk loss。总窗口 262144 token，单次生成 8192，120 轮，40 次生成检查、4 次优化检查；原生 cannbot skills 按需加载并去重。

KernelGen 数据固定为 `902a00e7c9492c15f4f8378017b57674fe6e8573`：317 个算子、3671 个 workload，按算子划分 285 train / 32 val，4 seeds。8 步实际只采样了 23 种算子；`require_all_tasks_qualified=false` 为显式探索模式，开训前完成了 GELU/AddCustom 真卡 reward 通路验收。

## 实际结果

| 步数 | 训练平均 reward | 完成 / 尝试 | 全用例通过 | 通过率（完成轨迹） | 无终判 | token 截断 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.265780 | 12/12 | 3 | 25.0% | 0 | 10 |
| 2 | 0.206199 | 10/12 | 2 | 20.0% | 2 | 8 |
| 3 | 0.428624 | 12/12 | 5 | 41.7% | 0 | 6 |
| 4 | 0.449932 | 9/12 | 4 | 44.4% | 3 | 5 |
| 5 | 0.307353 | 10/12 | 3 | 30.0% | 2 | 7 |
| 6 | 0.467482 | 11/12 | 5 | 45.5% | 1 | 6 |
| 7 | 0.514151 | 12/12 | 6 | 50.0% | 0 | 6 |
| 8 | 0.562388 | 12/12 | 7 | 58.3% | 0 | 5 |

96 条尝试中，88 条完成最终独立判题，35 条全用例通过。以完成轨迹为分母是 **39.8%**，以全部尝试为分母是 **36.5%**。8 条无终判均有基础设施失败记录，不能伪装成模型低分；用于并行对齐的 padding 不计为轨迹。

53/88 条触及 token 上限（60.2%），另 6 条以优化预算耗尽结束，因此总 truncated 为 59/88（67.0%）。最后一步 7/12 全用例通过，但各步算子不同，reward 从 0.266 到 0.562 不能直接归因为策略能力提升。

12 月 2 日 00:38:55 完成 8/8 更新，训练器报告约 36 小时 43 分。Ray 最终状态 SUCCEEDED。8 个 actor/optimizer、data loader 和 TransferQueue checkpoint 均已上传；最后一个在 01:54:30 完成。每步核验 55 个文件及传输校验、SHA256 manifest、远端文件/字节数与 manifest 回读。

原始训练步标量与按 session_id 关联的判题汇总保存于 [JSON 证据](evidence/kernelgen-8steps-20261202.json)。该文件不包含源码轨迹、逐 token 数组、模型权重或凭据。

## 每步任务

- Step 1: ForeachAddcmulScalarList, IouV2, StridesliceNegConcatV2
- Step 2: AlltoAllAllGatherBatchMatMul, FlashAttentionScore, GatherElementsV2
- Step 3: DeepNorm, FatreluMul, Isamin
- Step 4: MoeInitRoutingV2, RmsNormQuant, SwiGlu
- Step 5: GroupedBiasAddGrad, NsaCompressAttentionInfer, SwiGlu
- Step 6: AddRmsNormCast, RmsNorm, ScaledMaskedSoftmaxGradV2
- Step 7: AddSigmoidMulReduceSumD, MatmulReduceScatter, Sscal
- Step 8: GeluQuant, SwiGluGrad, UnalignAdd

## 边界

- 本轮证明混合算子生成、原生 skills、真实反馈、reward、参数更新和 checkpoint 持久化能够连续运行 8 步；不是全部 317 个算子的真卡资格认证。
- 没有固定验证集评估，没有超过 256K 的训练，也没有从本轮 step 8 再次恢复并更新的真卡证据。
- 退出清理中出现 DataLoader 子进程被 Killed 的 atexit 警告；发生在 8/8 更新与本地保存之后，最终 Ray 成功、HDFS 持久化已核验。该清理路径仍待整理。
- 新团队应按部署指南先完成所选任务的输入、reference、ABI 与原生判题验收，再启动正式训练。
