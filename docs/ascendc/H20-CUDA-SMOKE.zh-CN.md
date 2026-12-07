# H20 四卡 CUDA GELU 判题验收（2026-12-07）

已在四张 H20 上分别完成 nvcc 编译、真实 CUDA 执行和全部 7 个 KernelGen GELU 用例，合计 **28/28**。真实结果通过 Uni-Agent `managed_judge_result` 的任务、源码、种子、设备及 Polar ladder reward 校验。

这是仓库自带确定性 GELU 夹具的部署验收。没有调用模型生成内核，没有运行 NPU optimizer update，也没有新增训练曲线。四个进程使用各自设备和工作目录，但进程设备屏蔽不构成原生代码安全隔离；正式模型生成判题仍用独立单卡平台作业、最多并发四卡。

| GPU | 输入种子 | 通过用例 | ladder reward | 相对 PyTorch 几何平均 speedup |
|---|---|---|---|---|
| 0 | 22000 | 7/7 | 0.943474 | 0.8770× |
| 1 | 22071 | 7/7 | 0.945684 | 0.9171× |
| 2 | 22142 | 7/7 | 0.945460 | 0.9130× |
| 3 | 22213 | 7/7 | 0.944713 | 0.8993× |

此夹具主要验证链路，速度低于 PyTorch reference。高 reward 来自原 Polar correctness_banded 的正确性分段，不能将其理解为性能优化成功。性能来自同卡、同输入 reference/candidate 的同步墙钟计时；不能直接外推 L20，也不作为模型训练收益。

## 资源与环境

- Commercial AI-Infra / infra_public：BL 3、BU 47、guaranteed、HL，单机4 × NVIDIA H20 / 80 CPU / 921600 MiB RAM。
- 算力银行 job：`cj-20261207114128-xcfb2`。
- [Merlin run](https://ml.bytedance.net/development/instance/jobs/6fda8c43187621e4)：`6fda8c43187621e4`，Trial `466860522`。
- 实测每卡97871 MiB、compute capability 9.0，驱动535.261.03；Python3.12.4、torch2.9.1、CUDA13.1、pydantic2.12.5。
- 平台官方镜像：`hub.byted.org/base/lab.pytorch2:e941b9aaf7c1d4ba05af347d4ed11aa1`。pydantic 在本作业独立 venv 补齐；正式部署镜像应预装它，不能假定原始镜像已经完整。
- NPU 推理/训练 recipe 保留，本次未启动策略服务或训练作业。

## 修复与复现边界

第一次执行发现 KernelGen 的 evaluator 包入口提前导入 NPU profiler，导致纯 GPU 镜像缺少 torch_npu，判为基础设施失败、reward=null。修复只作用于支持包内的锁定文件：移除这些提前导入，保留直接引用的 generator/correctness 模块，另保留此前可选 torch.npu seed hook 的存在性守卫。原始和修改后摘要均写入支持包 manifest，不安装伪造的 torch_npu。

- 输入任务 SHA256：`7fd3fc82c42aca1c0238bd647e8212a5640986b909ec3ce55437acad1d8aa3ca`。
- 确定性夹具包 SHA256：`5db6d349afdf809190a18eef4d637bc4dc0011f7ab6c159e8e13be934fd65201`。
- 最终支持包 SHA256：`ca99a63375fb186bf9ed25dde71b7e12c225b1b96319017d4f0ed824ee0dee61`。
- 实验目录：GPU作业 `/tmp/uni-polar-qualification`，首轮失败保存在 `attempt-1`，最终结果 `results.json`，分卡完整报告 `gpu-{0..3}/judge_out/`。
- CPU控制机接收验证回执：`/tmp/lilac-h20-gelu-1207/h20-fixture-return-verified.json`。原始轻量指标也保存在本地 `work/h20-judge-1207/results.json`；这些临时运行目录不包含在发行包里。
- H20绑定全套 CPU 回归：925 passed / 6 skipped；修复 NPU 提前导入后 CUDA 定向回归：24 passed。新增测试在全新 Python 进程中阻止任何 torch_npu 导入，避免已有 NPU 环境掩盖问题。

正式 agent 实验下一步是固化完整 GPU 镜像与单卡隔离作业模板，连接 NPU 策略服务，验证模型生成→反馈修复→独立终判→NPU update。本次四卡 allocation 是有界实验作业，入口最多保持6小时，不依赖本地 SSH 长连接维持。
