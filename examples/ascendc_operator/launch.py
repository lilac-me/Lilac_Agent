"""Render, preflight, submit or resume Qwen operator training on NPU or CUDA."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import time
import importlib.metadata
import sys

from uni_agent.ascendc.project import bind_project


def validate(config):
    if config.get("schema_version") != 1:
        raise ValueError("Unknown training configuration schema")
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,100}", config["job_id"]):
        raise ValueError("Invalid job ID")
    resource, training, agent = (config[key] for key in ("resources", "training", "agent"))
    backend = resource.get("device", "npu")
    nodes = resource.get("nnodes", 1)
    if backend not in {"npu", "cuda"} or type(nodes) is not int or nodes < 1:
        raise ValueError("Use npu/cuda and a positive integer nnodes")
    if backend == "npu" and nodes != 1:
        raise ValueError("The existing NPU recipe supports one node")
    devices = resource["train_devices"]
    if not devices or len(set(devices)) != len(devices) or any(type(d) is not int or d < 0 for d in devices):
        raise ValueError("Training devices must be unique physical device IDs")
    cp, tp = resource["context_parallel"], resource["tensor_parallel"]
    if any(type(n) is not int or n < 1 for n in (cp, tp)) or len(devices) % cp or len(devices) % tp:
        raise ValueError("Training device count must be divisible by CP and TP")
    if backend == "cuda":
        from examples.cuda_operator.training import validate_resources
        validate_resources(config)
    if (training["max_prompt_tokens"] + training["max_response_tokens"] > training["context_tokens"]
            or training["context_tokens"] > 262144):
        raise ValueError("Token budgets exceed the validated 256K model window")
    for key in ("steps", "prompts_per_batch", "rollouts_per_prompt", "max_prompt_tokens", "max_response_tokens"):
        if type(training[key]) is not int or training[key] < 1:
            raise ValueError(f"Invalid training field: {key}")
    if agent["context_loading"] not in ("tools", "inline"):
        raise ValueError("Unknown skills context loading mode")
    if not 1 <= agent["max_output_tokens"] <= 65536:
        raise ValueError("Invalid single-request generation limit")
    for key in ("generation_checks", "optimization_checks", "max_turns"):
        if type(agent[key]) is not int or agent[key] < 1:
            raise ValueError(f"Invalid agent budget: {key}")
    if any("TOKEN" in key or "SECRET" in key or "PASSWORD" in key or "API_KEY" in key
           for key in config.get("environment", {})):
        raise ValueError("Do not store credentials in the training recipe")
    for key in ("run_dir", "model_path", "python", "uni_agent_root", "polar_root", "checkpoint_dir"):
        if not Path(config[key]).is_absolute():
            raise ValueError(f"Use an absolute shared/site path for {key}")
    return config


def checkpoint_check(path):
    path = Path(path)
    if not all((path / name).exists() for name in ("actor", "data.pt", "transfer_queue")):
        raise ValueError("Resume requires actor/optimizer, dataloader and TransferQueue checkpoint state")
    manifest_path = path / "uni-agent-checkpoint-manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        for name, record in manifest["files"].items():
            source = (path / name).resolve()
            if not source.is_relative_to(path.resolve()) or source.stat().st_size != record["size"]:
                raise ValueError("Restored checkpoint path/size differs from its manifest")
            h = hashlib.sha256()
            with source.open("rb") as stream:
                for chunk in iter(lambda: stream.read(8*1024*1024), b""):
                    h.update(chunk)
            if h.hexdigest() != record["sha256"]:
                raise ValueError("Restored checkpoint digest mismatch: " + name)
    return path


def preflight(config, *, live=False):
    validate(config)
    run = Path(config["run_dir"])
    manifest = json.loads((run / "dataset-manifest.json").read_text())
    judge = config.get("judge", {"operator_backend": "ascendc", "device": None})
    if (judge["operator_backend"] != manifest.get("operator_backend", "ascendc")
            or judge.get("device") != manifest.get("judge_device")):
        raise ValueError("Training judge target differs from the prepared dataset manifest")
    for task_id, entry in manifest["tasks"].items():
        task = json.loads((run / entry["stage"]).parent.joinpath("task.json").read_text())
        bind_project(run, {key: task[key] for key in ("task_id", "task_sha256", "op_name", "cases_total")})
    if manifest["split_by"] == "operator" and set(manifest["train_tasks"]) & set(manifest["val_tasks"]):
        raise ValueError("Training/validation operator leakage")
    for name in ("train.parquet", "val.parquet"):
        if not (run / name).is_file():
            raise ValueError("Missing parquet split: " + name)
    model = json.loads((Path(config["model_path"]) / "config.json").read_text())
    text = model.get("text_config", model)
    cp = config["resources"]["context_parallel"]
    for name in ("linear_num_key_heads", "linear_num_value_heads"):
        if text.get(name) and text[name] % cp:
            raise ValueError(f"GDN {name}={text[name]} cannot use CP{cp}")
    if text.get("max_position_embeddings", 0) < config["training"]["context_tokens"]:
        raise ValueError("Model configuration does not support the requested context; specify a validated RoPE recipe")
    if live:
        if not os.getenv("RH2_CHECKPOINT_HDFS"):
            raise ValueError("Set the platform-assigned RH2_CHECKPOINT_HDFS before a formal training submission")
        heartbeat = run / "managed-queue/controller-heartbeat"
        if not heartbeat.exists() or time.time() - float(heartbeat.read_text()) > 90:
            raise ValueError("Independent judge controller heartbeat is stale")
        if (run / "controller/auth-required.json").exists():
            raise ValueError("Remote platform authorization needs renewal before training")
        health_path = run / "controller/platform-health.json"
        health = json.loads(health_path.read_text()) if health_path.exists() else {}
        if manifest.get("operator_backend") == "cuda_cpp" and (
                health.get("operator_backend") != "cuda_cpp" or health.get("judge_device") != manifest["judge_device"]):
            raise ValueError("Controller health belongs to a different judge backend/device")
        if not health.get("reachable") or time.time() - health.get("checked_at", 0) > 120:
            raise ValueError("The remote controller has no recent authenticated platform health check")
        acceptance = json.loads((run / "acceptance.json").read_text())
        expected = hashlib.sha256((run / "dataset-manifest.json").read_bytes()).hexdigest()
        if acceptance.get("dataset_manifest_sha256") != expected or not acceptance.get("reward_signal_verified"):
            raise ValueError("This prepared dataset/runtime has no native reward-path acceptance")
        qualified = set(acceptance.get("qualified_task_sha256", []))
        if config.get("require_all_tasks_qualified", True):
            missing = [entry["op_name"] for entry in manifest["tasks"].values() if entry["task_sha256"] not in qualified]
            if missing:
                raise ValueError("Native task qualification is required before training: " + ", ".join(missing))
        import ray
        ray.init(address="auto", logging_level="ERROR")
        try:
            if config["resources"].get("device", "npu") == "cuda":
                from examples.cuda_operator.training import check_cluster
                check_cluster(config)
            else:
                count = len(config["resources"]["train_devices"])
                if ray.available_resources().get("NPU", 0) < count:
                    raise ValueError("The requested training NPU pool is not free")
                @ray.remote(num_cpus=0, resources={"NPU": count}, max_retries=0)
                def assigned_devices():
                    return os.getenv("ASCEND_RT_VISIBLE_DEVICES", "").split(",")
                assigned = ray.get(assigned_devices.remote(), timeout=90)
                if set(assigned) != set(map(str, config["resources"]["train_devices"])):
                    raise ValueError("Ray assigned a different physical training device pool")
        finally:
            ray.shutdown()
    return {"tasks": len(manifest["tasks"]), "rows": manifest["rows"], "split_by": manifest["split_by"],
            "context_parallel": cp, "context_tokens": config["training"]["context_tokens"]}


def render(config, resume=None):
    validate(config)
    run = Path(config["run_dir"])
    output = run / "deployment" / config["job_id"]
    output.mkdir(parents=True, exist_ok=True)
    resolved = {"config": config, "resume_from": str(resume) if resume else None,
                "dataset_manifest_sha256": hashlib.sha256((run / "dataset-manifest.json").read_bytes()).hexdigest()}
    previous = output / "resolved.json"
    if previous.exists() and json.loads(previous.read_text()) != resolved:
        raise ValueError("This job ID already has a different frozen recipe; use a new job ID")
    t, r, a = (config[key] for key in ("training", "resources", "agent"))
    env = {"PATH": str(Path(config["python"]).parent) + ":" + os.environ.get("PATH", ""),
           "PYTHONPATH": f"{config['uni_agent_root']}:{config['uni_agent_root']}/verl:{config['polar_root']}/src",
           "ASCEND_RT_VISIBLE_DEVICES": ",".join(map(str, r["train_devices"])),
           "NNODES": "1", "NGPUS_PER_NODE": str(len(r["train_devices"])), "USP_SIZE": str(r["context_parallel"]),
           "EXPERT_SIZE": "1", "GEN_TP": str(r["tensor_parallel"]), "INFER_DP": "1", "INFER_EP": "1",
           "MAX_PROMPT_LENGTH": str(t["max_prompt_tokens"]), "MAX_RESPONSE_LENGTH": str(t["max_response_tokens"]),
           "TRAIN_PROMPT_BSZ": str(t["prompts_per_batch"]), "PPO_MINI_BATCH_SIZE": str(t["prompts_per_batch"]),
           "N_RESP_PER_PROMPT": str(t["rollouts_per_prompt"]), "CONCURRENCY": str(t["prompts_per_batch"]*t["rollouts_per_prompt"]),
           "GATEWAY_COUNT": "1", "ROLLOUT_GPU_MEM_UTIL": str(t["rollout_memory_utilization"]),
           "NUM_WARMUP_BATCHES": "0", "LOSS_MODE": "vanilla", "USE_DYNAMIC_BSZ": "False",
           "RUNTIME_ENV": str(output / "runtime.yaml"), "MODEL_PATH": config["model_path"],
           "SERVED_MODEL_NAME": "ua-ascendc-qwen", "TRAIN_FILE": str(run / "train.parquet"), "TEST_FILE": str(run / "val.parquet"),
           "CKPTS_DIR": config["checkpoint_dir"], "AGENT_LOG_DIR": str(run / "logs/agents"),
           "TENSORBOARD_DIR": str(run / "tensorboard"), "TASK_CONFIG": config["uni_agent_root"]+"/examples/ascendc_operator/task_config.yaml",
           "PROJECT_NAME": "Uni-Agent-AscendC", "EXP_NAME": config["job_id"], "RAY_AUTH_MODE": "token",
           "RAY_API_SERVER_ADDRESS": r["ray_address"], "UNI_AGENT_T2A_RUN": str(run),
           "UNI_AGENT_T2A_JUDGE_QUEUE": str(run / "managed-queue"), "UNI_AGENT_T2A_INFERENCE_PROFILE": "vime",
           "UNI_AGENT_T2A_CONTEXT_LOADING": a["context_loading"], "UNI_AGENT_MAX_OUTPUT_TOKENS": str(a["max_output_tokens"]),
           "UNI_AGENT_CONTEXT_TOKENS": str(t["context_tokens"]),
           "UNI_AGENT_MAX_TURNS": str(a["max_turns"]), "UNI_AGENT_GENERATION_CHECKS": str(a["generation_checks"]),
           "UNI_AGENT_OPTIMIZATION_CHECKS": str(a["optimization_checks"]), "UNI_AGENT_DEDUP_SKILLS": str(int(a["deduplicate_skills"])),
           "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "OMP_NUM_THREADS": "2",
           "VLLM_VERSION": "0.23.0", "VLLM_ASCEND_ENABLE_NZ": "0", "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
           "HCCL_INTRA_ROCE_ENABLE": "1", **config.get("environment", {})}
    flags = [f"trainer.total_training_steps={t['steps']}", "trainer.save_freq=1", "trainer.max_actor_ckpt_to_keep=2",
             "actor_rollout_ref.rollout.enforce_eager=True", "actor_rollout_ref.rollout.max_num_batched_tokens=4096",
             "actor_rollout_ref.rollout.max_num_seqs=4", f"actor_rollout_ref.rollout.agent.num_workers={len(r['train_devices'])//r['tensor_parallel']}",
             "actor_rollout_ref.actor.veomni.chunk_gated_delta_rule_implementation=npu_ascendc",
             "actor_rollout_ref.actor.veomni.causal_conv1d_implementation=npu",
             "actor_rollout_ref.model.use_fused_kernels=True", "actor_rollout_ref.actor.veomni.cross_entropy_loss_implementation=chunk_loss",
             "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1", "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1",
             "actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=512",
             "actor_rollout_ref.actor.veomni.enable_fsdp_offload=True", "actor_rollout_ref.actor.veomni.param_offload=False",
             "actor_rollout_ref.actor.veomni.optimizer_offload=False", "actor_rollout_ref.actor.veomni.enable_async_activation_offload=True",
             'actor_rollout_ref.actor.veomni.activation_offload_modules=["model.language_model.layers.{*}"]',
             "actor_rollout_ref.actor.veomni.activation_offload_host_cache_limit_gb=0",
             "++data.apply_chat_template_kwargs.enable_thinking=True", "++data.apply_chat_template_kwargs.preserve_thinking=True",
             "actor_rollout_ref.rollout.temperature=1.0", "actor_rollout_ref.rollout.top_p=0.95", "actor_rollout_ref.rollout.top_k=20",
             "++actor_rollout_ref.rollout.custom.agent_framework.reasoning_parser_name=qwen3",
             "++actor_rollout_ref.rollout.custom.agent_framework.anthropic_prompt_transform_fqn=examples.ascendc_operator.polar_builder.format_polar_vllm_prompt",
             "++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.runner_fqn=examples.ascendc_operator.managed_project.run_episode",
             "++actor_rollout_ref.rollout.custom.agent_framework.framework_class_fqn=uni_agent.framework.framework.GatewayAgentFramework",
             "trainer.resume_mode=resume_path" if resume else "trainer.resume_mode=disable"]
    if resume:
        flags.append("trainer.resume_from_path=" + str(Path(resume).resolve()))
    cuda = r.get("device", "npu") == "cuda"
    if cuda:
        from examples.cuda_operator.training import configure
        env, flags = configure(config, env, flags)
    # Credentials are not serialized into the Ray runtime file.
    import yaml
    runtime = {"env_vars": env, "py_executable": config["python"]}
    (output / "runtime.yaml").write_text(yaml.safe_dump(runtime))
    lines = ["#!/usr/bin/env bash", "set -eo pipefail",
             *["export " + key + "=" + shlex.quote(value) for key, value in env.items()]]
    for source in config.get("source_env", []):
        lines.append("source " + shlex.quote(source))
    lines += ["set -u",
              shlex.quote(config["python"]) + " - " + shlex.quote(str(output / "runtime.yaml")) + " <<'PY'",
              "import os, sys, yaml",
              "from pathlib import Path",
              "path=Path(sys.argv[1]); value=yaml.safe_load(path.read_text())",
              "for key in " + repr(("PATH", "PYTHONPATH", "LD_LIBRARY_PATH", "CUDA_HOME") if cuda else
                  ("PATH", "PYTHONPATH", "LD_LIBRARY_PATH", "ASCEND_CUSTOM_OPP_PATH", "ASCEND_HOME_PATH",
                   "ASCEND_OPP_PATH", "ASCEND_TOOLKIT_HOME", "ASCEND_AICPU_PATH", "TBE_IMPL_PATH")) + ":",
              "    if key in os.environ: value['env_vars'][key]=os.environ[key]",
              "temporary=path.with_suffix('.new'); temporary.write_text(yaml.safe_dump(value)); temporary.replace(path)",
              "PY",
              "cd " + shlex.quote(config["uni_agent_root"]),
              'if [[ "${1:-}" == "--check-config" ]]; then',
              '  ray() { while [[ $# -gt 0 && "$1" != -- ]]; do shift; done; shift; "$@" --cfg job; }',
              "else", "  ray() { if [[ $1 == job && $2 == submit ]]; then shift 2; command ray job submit --submission-id "
              + shlex.quote(config["job_id"]) + ' "$@"; else command ray "$@"; fi; }', "fi", "export -f ray",
              "exec bash " + shlex.join(["examples/cuda_operator/train_gpu.sh" if cuda else
                                         "examples/ascendc_operator/train_npu.sh", *flags])]
    script = output / "launch.sh"; script.write_text("\n".join(lines)+"\n")
    (output / "resolved.json").write_text(json.dumps(resolved, indent=2))
    versions = {"python": sys.version, "packages": {}, "code": {}}
    for name in ("torch", "torch-npu", "vllm", "vllm-ascend", "veomni", "transformers", "ray", "TransferQueue"):
        try:
            versions["packages"][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions["packages"][name] = None
    for name, path in (("uni_agent", Path(config["uni_agent_root"])),
                       ("verl", Path(config["uni_agent_root"]) / "verl"), ("polar", Path(config["polar_root"]))):
        if path.exists():
            head = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
            diff = subprocess.check_output(["git", "-C", str(path), "diff", "HEAD", "--", "."])
            untracked = subprocess.check_output(["git", "-C", str(path), "ls-files", "--others", "--exclude-standard", "-z"])
            files = {}
            for rel in untracked.decode().split("\0"):
                source = path / rel
                if rel and source.is_file() and source.stat().st_size < 16*1024*1024:
                    files[rel] = hashlib.sha256(source.read_bytes()).hexdigest()
            versions["code"][name] = {"head": head, "tracked_diff_sha256": hashlib.sha256(diff).hexdigest(), "untracked": files}
    environment_lock = output / "environment-lock.json"
    if environment_lock.exists() and json.loads(environment_lock.read_text()) != versions:
        raise ValueError("Code or dependencies changed after this job was frozen; use a new job ID")
    environment_lock.write_text(json.dumps(versions, indent=2))
    return script


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["render", "preflight", "train", "resume"])
    cli.add_argument("config", type=Path)
    cli.add_argument("--checkpoint", type=Path)
    args = cli.parse_args()
    config = validate(json.loads(args.config.read_text()))
    if args.action == "train" and any(Path(config["checkpoint_dir"]).glob("global_step_*")):
        raise ValueError("Fresh training requires a new checkpoint directory; use resume for existing state")
    if args.action == "resume":
        if not args.checkpoint:
            cli.error("resume requires --checkpoint")
        checkpoint_check(args.checkpoint)
    elif args.checkpoint:
        cli.error("--checkpoint is only valid with resume")
    report = preflight(config, live=args.action in {"train", "resume"})
    script = render(config, args.checkpoint)
    print(json.dumps({**report, "launcher": str(script)}), flush=True)
    if args.action == "preflight":
        subprocess.run(["bash", str(script), "--check-config"], check=True)
    if args.action in {"train", "resume"}:
        from ray.job_submission import JobSubmissionClient
        client = JobSubmissionClient(config["resources"]["ray_address"])
        if any(job.submission_id == config["job_id"] for job in client.list_jobs()):
            raise ValueError("This job ID already exists; inspect it before assigning a new submission ID")
        subprocess.run(["bash", str(script)], check=True)
        Path(config["run_dir"], "managed-submitted").write_text(config["job_id"])
        monitor_config = script.parent / "training.json"
        monitor_config.write_text(json.dumps(config, indent=2))
        with (script.parent / "monitor.log").open("a") as log:
            import yaml
            monitor_env = {**os.environ, **yaml.safe_load((script.parent / "runtime.yaml").read_text())["env_vars"]}
            subprocess.Popen([config["python"], "-u", "-m", "examples.ascendc_operator.monitor", str(monitor_config)],
                             cwd=config["uni_agent_root"], stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                             env=monitor_env, start_new_session=True)


if __name__ == "__main__":
    main()
