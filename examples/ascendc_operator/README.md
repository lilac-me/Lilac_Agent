# AscendC operator generation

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

## Check the integration on CPU

The optional integration test uses the real Polar T2A renderer, profile expander, judge scoring function, native Uni-Agent runner and Anthropic Gateway route. It supplies deterministic model output and device measurements and checks the resulting score, token IDs, masks and log probabilities.

```bash
ASCENDC_POLAR_ROOT="$POLAR_ROOT" PYTHONPATH=".:verl:$POLAR_ROOT/src" python -m pytest -q \
  tests/uni_agent/tasks/test_ascendc_operator_on_cpu.py \
  tests/uni_agent/tasks/test_ascendc_polar_contract_on_cpu.py
```
