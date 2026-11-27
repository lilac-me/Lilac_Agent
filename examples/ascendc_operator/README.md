# AscendC operator generation

## 通用 KernelGen Agentic RL 入口

新部署从 [部署与训练指南](DEPLOYMENT.zh-CN.md) 开始，并参考 [架构说明](ARCHITECTURE.zh-CN.md) 和 [验证记录](VALIDATION.zh-CN.md)。该入口使用原生多算子数据加载器、cannbot skills、独立平台 Polar 判题、持久控制器及统一 train/resume 配置。下文保留早期 GELU 实验及其他 Polar 接法的说明。

## Full PyTorch-to-AscendC GELU projects

Use `examples.ascendc_operator.managed_project.run_episode` to train a policy to implement both the host and device C++ files for the PyTorch GELU reference. Uni-Agent records the multi-turn policy trajectory and log probabilities. The runner loads the Polar T2A generator role. The policy can invoke the installed cannbot skills by name, read their references and revise its sources after compiler and device feedback.

Set `UNI_AGENT_T2A_CONTEXT_LOADING=tools` to load source files and skill instructions through the policy's Read and Skill calls, as in the native VIME workflow. The default `inline` mode also includes the translator and initial source in the first prompt. The episode records the selected mode; use the same mode for acceptance and training. Both modes expose the same skill bundle and evaluator.

Set `UNI_AGENT_T2A_RUN` to the shared experiment directory and `UNI_AGENT_T2A_JUDGE_QUEUE` to the queue served by the independent Polar evaluator. The experiment directory contains the prepared train and validation parquet files, the workload manifest, and the prepared Polar workspace under `staging/`. Each request identifies the workload seed, candidate digest and evaluation phase. The evaluator returns the native metrics, ladder reward and bounded diagnostics for that exact archive. A site controller can return a verified native compiler failure from an isolated CPU build. Compilable candidates run on a separate 910B2 job. The highest-scoring source is submitted to a fresh independent NPU job for the terminal reward.

For the CANN 9.1 image, export `docs/api`, `include`, `examples` and `impl` from the official `cann/asc-devkit` tag `v9.1.0` (commit `e5451c7feba11f9e259f4fbc19c4bf82f8c0496c`) under `staging/.claude/skills/ascendc-docs-search/references/asc-devkit/`. The policy can use Read, Glob or Grep under `/opt/asc-devkit` or `$ASC_DEVKIT_DIR`. This maps the `docs/zh/api` path in the original skill to the versioned `docs/api` tree. A basename read returns the matching page or a list of matching locations.

The runner retains every distinct source archive, tool calls and feedback under `managed-episodes/`. Its terminal record links the chosen archive, independent judge job and Uni-Agent session. The training scalar is `critic/rewards/mean`. The GELU pass rate uses the number of sampled kernels that pass all seven numerical cases.

## GELU vector kernel profile

For an Ascend 910B2 worker with CANN 9.1, the `gelu_vector` profile provides a narrower task for learning vector code. The policy writes AscendC instructions for a float32 tile. The fixed I/O code handles fp32, fp16, bf16 and partial tiles. The Uni-Agent runner `examples.ascendc_operator.vector_task.run_episode` submits the policy's source to the Polar rollout URL in `GELU_POLAR_URL`. Polar's standard `operator_judge` copies the submission into a fresh runtime and returns the `correctness_banded` reward.

Configure the agent harness as `examples.ascendc_operator.vector_polar:SubmitVectorProgram` and the paired runtimes as `examples.ascendc_operator.vector_polar:VectorProgramRuntime`. Set each runtime's `allow_internet` to false and its workdir to `/work`. The agent runtime takes `kwargs.role=agent`. The evaluator uses `refresh_runtime=true`, `kwargs.role=judge` and a workload seed. Set the judge command to `evaluate-gelu-vector`, the submission path and destination to `candidate.ascpart`, and the operator name to `Gelu`.

The Polar service reads `GELU_BWRAP` (absolute Bubblewrap binary) and `GELU_JUDGE_LAUNCHER` (trusted site launcher). That launcher takes a source path, output directory and `--seed`. It leases one physical NPU from 0–3 with Polar's `npu_lease_exec.py` and runs `python -m examples.ascendc_operator.vector_judge` with those arguments. Provide `GELU_SPEC_DIR` for the official `rl-seed-task/level2/Gelu`, `GELU_VERDICT_DIR` for durable measurements and the KernelGen `npu-kernelbench/src` on `PYTHONPATH`. Put `bwrap` on the launcher's `PATH`. Source and binary digests accompany the verdict.

Each fresh build runs without network or NPU devices. The device executor accepts a bounded sequence of vector instructions in its fixed, bounds-checked launch ABI. It compares all seven official workloads to the CPU reference, checks output guards and measures correct cases against PyTorch GELU on the leased NPU. Free-form multi-file engineering tasks use the T2A execution host described below.

Generate the native training data with `python -m examples.ascendc_operator.vector_task prepare OUTPUT_DIR`. The resulting train and validation splits differ in their input seeds. Set the runner FQN to the function above and use the AscendC reward adapter with the NPU training recipe.

## Inject cannbot skills

Select skill directories from the cannbot checkout and export their committed contents into a new shared directory. The bundle manifest records the full Git commit, source paths, names and descriptions. Each package includes its tracked references, templates and scripts. The exporter accepts regular files and directories.

```bash
python -m uni_agent.skills --repo "$CANNBOT_ROOT" --revision e0a73261420b21cb5804bf88419d91a4380abf58 \
  --output "$SKILL_BUNDLE" \
  plugins-official/ops-perf-optimize/skills/ascendc-performance-review \
  plugins-official/ops-registry-invoke/skills/ascendc-build-system
```

For the short vector-kernel control, set `UNI_AGENT_SKILL_BUNDLE` to this directory in the Ray runtime environment. That runner advertises the selected skills to the model and provides the `read_skill` tool. It reads SKILL.md and relative Markdown references, with a 1,000-character page and at most three successful reads per episode. Tool results return through the same Uni-Agent Gateway session. Only the final source goes to Polar. The control launcher gives this variant its own log and checkpoint directories and uses the same 1,024-token prompt and 1,024-token response limits as the baseline. Leaving the variable unset runs the original single-call task.

The full-project runner uses the prepared `.claude/skills/` tree, its `Skill` tool and file reads instead of these short-control limits. It returns Polar's `polar_skill_feedback` after each evaluation, including the skills required for the diagnosed failure. The policy records skill invocations and can read conditional references before editing either C++ file. The full-project experiment and the short vector controls differ in task scope, context and evaluator; report them with these distinctions rather than treating the three curves as a controlled skills-only ablation.

For a multi-file project, pass `--skill-bundle "$SKILL_BUNDLE"` to `prepare_topology` on the Polar host. It installs the selected directories into the agent workspace's `.claude/skills/<name>` after the normal T2A preparation. A selected skill takes precedence over an existing package of the same name. Claude Code discovers it through its standard Skill tool and can open its references and templates in the project. The independent judge receives the kernel submission.

## Multi-file AscendC projects

### Iterating the GELU kernel on a shared NPU worker

`examples.ascendc_operator.iterative_gelu.run_episode` keeps candidate generation and revisions in one recorded
Uni-Agent Gateway session. It offers `read_skill` and `check_gelu`. The latter takes the constrained AscendC source
and returns real Polar diagnostics, mismatched input/output examples or per-case timings. The episode has up to 40
generation attempts and four optimization attempts after the first correct candidate. It stops early at a measured
1.1× geometric-mean speedup over PyTorch. Equivalent programs reuse the earlier candidate verdict. The first
highest-scoring source is retained, and a separate Polar task recompiles and remeasures it for the terminal GRPO reward.

Use the same `vector_task prepare` dataset and configure the runner FQN above. In the Ray runtime set
`UNI_AGENT_SKILL_BUNDLE`, `GELU_POLAR_URL`, `GELU_VERDICT_DIR` (the judge's shared measurement archive), and
`GELU_EPISODES_DIR` (a fresh run-specific directory). Per-episode files include candidate source and feedback,
`best.ascpart` and the independent `final.json`. The 27B deployment uses its native 262,144-token window, 8,192
prompt plus 253,952 response tokens, with chunked prefill capped at 4,096 tokens per scheduler batch. Actual trajectory
length is measured from the session tokens. The device template still owns host code, memory transfers and launch.

### Running full projects

The managed GELU deployment uses `examples.ascendc_operator.managed_project.run_episode` with a
Uni-Agent tool loop and disposable platform Polar judge jobs. Its `staging` directory contains the
PyTorch input, project skeleton, original role and cannbot skills. Set `UNI_AGENT_T2A_RUN` and
`UNI_AGENT_T2A_JUDGE_QUEUE` to a fresh run and its authenticated controller queue. Model writes are
limited to the host/device C++ files. Compiler diagnostics and Polar's skill route return to the
same policy session; the best measured source receives an independent final judgment. Exhausted
tool or token budgets retain `truncated=true` and the measured reward. Infrastructure failures
raise an error instead of producing a correctness score.

For a failed-source acceptance episode, `qualification_goal="reward_signal"` stops after the model
follows the initial skill route and a changed implementation receives a positive, finite reward
from the real seven-case device evaluation. Zero passing cases can qualify. This mode verifies the
reward pipeline and does not claim full correctness. `qualification.validate_qualification`
also checks recorded policy tokens, source provenance, reward parity and termination metadata;
the default `correctness` mode retains the full 7/7 requirement. This acceptance setting does not
shorten normal training episodes. `UNI_AGENT_T2A_INFERENCE_PROFILE=vime` selects the Polar prompt
transform, thinking preservation and 65,536-token per-request budget in the managed deployment.

`ascendc_operator` is a native Uni-Agent task for multi-file AscendC projects. The reference workload is VIME's `run-qwen36-35b-polar-ascendc.sh` with Polar's T2A profile. Uni-Agent/verl runs the policy and optimizer. Each sampled episode opens one Uni-Agent Gateway session and submits one operator task to Polar. Polar launches Claude Code in its agent sandbox. Its model calls go to that session's Anthropic Messages endpoint, so Uni-Agent records the serving model's tokens, loss masks and rollout log probabilities.

Polar retains the project skeleton, skills, check budgets, host NPU leases, best-candidate retention and isolated fresh judge. The judge recompiles the selected tarball and measures correctness and speedup. Its `correctness_banded` terminal reward feeds GRPO. A judged incorrect implementation remains a training sample. A failed sandbox, invalid judgment or interrupted session is rejected. Runner cancellation targets the individual Polar task. Polar's execution and post-run deadlines also bound tasks abandoned by a dead runner.

## Set up the execution host

Use the Polar implementation at `e57fa702` or a compatible version. The sandbox host needs access to its Docker daemon, the matching CANN/Claude Code image, the T2A runtime and benchmark assets. Configure a **dedicated** instance with site addresses, ports, image, SoC and the assigned NPU pool in a copy of `deploy/ascend_operator/profile.t2a.yaml`. Use the actual physical device IDs assigned to the sandbox host. Keep this pool disjoint from policy inference and optimizer devices. Every sandbox must be able to reach the per-session Uni-Agent Gateway URL advertised by Ray. The Polar control service should be reachable only by trusted cluster clients.

Run these commands with the Polar environment on that host. `POLAR_ROOT` and `UNI_ROOT` refer to the two checkouts, `SITE_PROFILE` to the site profile, and `OP_ASSETS` to the benchmark directory containing the original `.py` and matching `.json` files. Use separate asset directories for datasets with and without case sidecars.

```bash
export PYTHONPATH="$UNI_ROOT:$POLAR_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
eval "$(python "$POLAR_ROOT/deploy/ascend_operator/tools/load_polar_profile.py" \
    --repo-root "$POLAR_ROOT" --profile "$SITE_PROFILE")"
python -m examples.ascendc_operator.prepare_topology --topology "$POLAR_TOPOLOGY" \
    --assets-dir "$OP_ASSETS" --output "$POLAR_LOG_DIR/uni-agent-topology.yaml"
```

Use the normal Polar host supervision and budget watcher for this run with the new topology. The two foreground service commands, in separate terminals with the same environment, are

```bash
polar serve_rollout --config "$POLAR_LOG_DIR/uni-agent-topology.yaml"
polar serve_gateway --config "$POLAR_LOG_DIR/uni-agent-topology.yaml"
```

The topology helper preserves agent and judge mounts and lease settings. It binds the model and inference route per sample and installs a Polar builder that leaves token recording to Uni-Agent. Health-check registration via `GET /nodes` on the rollout service. Polar's optional upstream inference health probe has no model to probe on this deployment.

## Prepare the splits and train

Start in the Uni-Agent root with its pinned `verl` submodule and the upstream Ascend VeOmni/vLLM training environment. The converter preserves the original user instruction and operator identity. Split by operator before conversion and make the parquet files visible to the Ray workers.

```bash
python -m examples.ascendc_operator.prepare_data "$TRAIN_JSONL" "$TRAIN_FILE"
python -m examples.ascendc_operator.prepare_data "$VAL_JSONL" "$TEST_FILE"
```

Put `UNI_AGENT_POLAR_URL` (the Polar **rollout** service URL) in the Ray runtime YAML's `env_vars`. Ship the Uni-Agent working directory to workers or put the checkout and task config on a shared path. Set `RUNTIME_ENV`, `MODEL_PATH`, `TRAIN_FILE`, `TEST_FILE`, `NNODES` and `NGPUS_PER_NODE` to the actual training deployment. The launcher inherits the upstream Qwen3 MoE NPU recipe. Match `GEN_TP`, `INFER_DP`, `INFER_EP`, `USP_SIZE` and `EXPERT_SIZE` to the model and topology. `CONCURRENCY` defaults to 4, group size to 8. Use `CONCURRENCY=1` for a single sandbox. Submit to the configured Ray cluster with

```bash
bash examples/ascendc_operator/train_npu.sh
```

The launcher enables console and TensorBoard logging. Set `TENSORBOARD_DIR` on the driver for a shared output location. The scorer reports the judge's score and accuracy, plus measured speedup and case counts when available. One sandbox NPU can validate an operator. Model rollout and optimization have separate resource requirements.

### Long-context training and recovery

For Qwen3.5-family GDN models, the Ulysses degree must divide the GDN key and value head counts before the Q/K repetition. The 27B model with 16 key heads and 48 value heads can use CP4; CP12 is not a valid substitute simply because twelve training devices are available. The GELU deployment uses a 262,144-token trajectory budget, CP4, chunked loss, checkpointed decoder layers and microbatch size one.

VeOmni's `enable_async_activation_offload` can offload decoder checkpoint inputs with `activation_offload_modules=['model.language_model.layers.{*}']`. On older VeOmni versions, supply this explicit plan; those versions do not accept a host-cache-limit argument. Native FSDP2 `enable_fsdp_offload=True` additionally keeps parameter shards, gradients and optimizer states on CPU during training. This differs from `param_offload`/`optimizer_offload`, which move state between training and inference phases. With native FSDP2 offload, disable these manual flags and let the policy manage placement. The engine uses the FSDP2 gradient-norm helper and stages one tensor at a time for rollout weight export.

If a job fails before its first optimizer update, `FirstBatchReplayFramework` can reuse exact finalized first-batch gateway trajectories from the unchanged initial policy. Set `UNI_AGENT_FIRST_BATCH_REPLAY` to a verified manifest and `trainer.resume_mode=disable`. The loader validates the model identity, data/configuration hashes, sample seeds, token arrays, independent final reward and source digest. Failed samples remain failures; their candidate rewards are not promoted into final samples. From step two onward, the framework uses fresh policy rollouts. This recovery mechanism is not a substitute for resuming a checkpoint after an optimizer update.

## Check the integration on CPU

The optional integration test uses the real Polar T2A renderer, profile expander, judge scoring function, native Uni-Agent runner and Anthropic Gateway route. It supplies deterministic model output and device measurements and checks the resulting score, token IDs, masks and log probabilities.

```bash
ASCENDC_POLAR_ROOT="$POLAR_ROOT" PYTHONPATH=".:verl:$POLAR_ROOT/src" python -m pytest -q \
  tests/uni_agent/tasks/test_ascendc_operator_on_cpu.py \
  tests/uni_agent/tasks/test_ascendc_polar_contract_on_cpu.py
```
