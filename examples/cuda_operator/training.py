"""CUDA training selection and per-node checks; judge GPUs are a separate pool."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def validate_resources(config):
    r = config["resources"]
    if r["train_devices"] != list(range(len(r["train_devices"]))):
        raise ValueError("CUDA train_devices must enumerate the node-local visible pool from zero")
    if not r.get("expected_device"):
        raise ValueError("CUDA training requires expected_device")
    if any("Ascend" in path for path in config.get("source_env", [])):
        raise ValueError("CUDA training cannot source an Ascend environment")
    for key in config.get("environment", {}):
        if key.startswith(("ASCEND", "HCCL", "VLLM_ASCEND")) or key == "CUDA_VISIBLE_DEVICES":
            raise ValueError("Ray owns CUDA device assignment; remove NPU/device-mask overrides")
    world = len(r["train_devices"]) * r.get("nnodes", 1)
    batch = config["training"]["prompts_per_batch"] * config["training"]["rollouts_per_prompt"]
    # The pinned verl static-batch validator requires divisibility by the full
    # GPU world, even though VeOmni also uses Ulysses sequence parallelism.
    if batch % world:
        raise ValueError("Rollout batch must be divisible by the static training GPU world size")
    if r.get("local_storage", False):
        if not r.get("control_node_id") or len(set(r.get("node_ids", []))) != r.get("nnodes", 1):
            raise ValueError("Local storage requires the control node and every training Ray node ID")
        if r["control_node_id"] not in r["node_ids"]:
            raise ValueError("Control node must belong to the training pool")
        if not isinstance(r.get("control_node_resource"), str) or not r["control_node_resource"]:
            raise ValueError("Local storage requires a unique control_node_resource for TransferQueue")


def configure(config, env, flags):
    r = config["resources"]
    env = {k: v for k, v in env.items() if not k.startswith(("ASCEND", "HCCL", "VLLM_ASCEND"))}
    # Version discovery belongs to the installed CUDA vLLM, not the NPU image.
    env.pop("VLLM_VERSION", None)
    env.update(NNODES=str(r.get("nnodes", 1)), PROJECT_NAME="Uni-Agent-CUDA",
               SERVED_MODEL_NAME="ua-cuda-qwen")
    if r.get("local_storage", False):
        env.update(UNI_AGENT_CONTROL_NODE_ID=r["control_node_id"],
                   UNI_AGENT_TRAIN_NODE_IDS=json.dumps(r["node_ids"]),
                   UNI_AGENT_PERSIST_CHECKPOINT_DIR=config["checkpoint_dir"] + "-gathered")
        flags.extend([
            "trainer.checkpoint_callback_class=examples.cuda_operator.checkpoint.GatherCheckpoint",
            "++actor_rollout_ref.rollout.custom.agent_framework.control_node_id=" + r["control_node_id"],
            "++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.node_id=" + r["control_node_id"],
            # TransferQueue 0.1.11 writes storage snapshots into the driver's
            # local staging directory before the distributed FSDP collector.
            "++transfer_queue.backend.SimpleStorage.required_node_resource=" + r["control_node_resource"],
        ])
    replacements = {
        "actor_rollout_ref.actor.veomni.chunk_gated_delta_rule_implementation": "fla",
        "actor_rollout_ref.actor.veomni.causal_conv1d_implementation": "fla",
        "actor_rollout_ref.rollout.agent.num_workers": str(
            r.get("nnodes", 1) * len(r["train_devices"]) // r["tensor_parallel"]),
    }
    recovery = config.get("initial_rollout_recovery")
    if recovery:
        env["UNI_AGENT_INITIAL_ROLLOUT_RECOVERY"] = str(Path(recovery).resolve())
        replacements["++actor_rollout_ref.rollout.custom.agent_framework.framework_class_fqn"] = (
            "examples.cuda_operator.recovery_framework.InitialBatchRecoveryFramework")
    flags = [key + "=" + replacements.get(key, value) for key, value in
             (flag.split("=", 1) for flag in flags)]
    return env, flags


def check_cluster(config):
    """Reserve every requested node together, check hardware, paths and CUDA ops."""
    import ray
    from ray.util.placement_group import placement_group, remove_placement_group
    from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy

    r = config["resources"]
    if r.get("local_storage", False):
        eligible = [node["NodeID"] for node in ray.nodes() if node["Alive"] and
                    node["Resources"].get(r["control_node_resource"], 0) > 0]
        if eligible != [r["control_node_id"]]:
            raise ValueError("TransferQueue resource must select only the configured control node")
    nodes, count = r.get("nnodes", 1), len(r["train_devices"])
    manifest = Path(config["run_dir"], "dataset-manifest.json")
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    group = placement_group([{"GPU": count}] * nodes, strategy="STRICT_SPREAD")
    refs = []
    try:
        ray.get(group.ready(), timeout=90)

        @ray.remote(num_cpus=0, num_gpus=count, max_retries=0)
        def probe():
            import torch
            if torch.cuda.device_count() != count:
                raise ValueError("CUDA node exposes the wrong device count")
            for index in range(count):
                if torch.cuda.get_device_name(index) != r["expected_device"]:
                    raise ValueError("Wrong training GPU model: " + torch.cuda.get_device_name(index))
                if (torch.ones(1, device=f"cuda:{index}") + 1).item() != 2:
                    raise ValueError("CUDA device arithmetic failed")
            if hashlib.sha256(manifest.read_bytes()).hexdigest() != digest:
                raise ValueError("Nodes do not have the same prepared task manifest")
            for path in (config["python"], config["model_path"], config["polar_root"],
                         Path(config["run_dir"], "train.parquet")):
                if not Path(path).exists():
                    raise ValueError("Training path missing on a CUDA node: " + str(path))
            return ray.get_runtime_context().get_node_id()

        for index in range(nodes):
            refs.append(probe.options(scheduling_strategy=PlacementGroupSchedulingStrategy(
                placement_group=group, placement_group_bundle_index=index)).remote())
        assigned = ray.get(refs, timeout=90)
        if len(set(assigned)) != nodes:
            raise ValueError("Training nodes were not placed on distinct machines")
        if r.get("node_ids") and set(assigned) != set(r["node_ids"]):
            raise ValueError("Ray assigned nodes outside the configured training pool")
    finally:
        for ref in refs:
            ray.cancel(ref, force=True)
        remove_placement_group(group)
