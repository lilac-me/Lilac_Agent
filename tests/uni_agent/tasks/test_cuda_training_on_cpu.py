import json
import os
import subprocess
from pathlib import Path

import pytest
import yaml

from examples.ascendc_operator import launch

ROOT = Path(__file__).parents[3]


@pytest.fixture
def config(tmp_path):
    value = json.loads((ROOT / "examples/cuda_operator/train.a100-l20.example.json").read_text())
    value["run_dir"] = str(tmp_path)
    (tmp_path / "dataset-manifest.json").write_text("{}")
    return value


def test_gpu_recipe_effective_command(config, tmp_path):
    script = launch.render(config)
    runtime = yaml.safe_load(script.with_name("runtime.yaml").read_text())
    env = runtime["env_vars"]
    assert env["NNODES"] == "2" and env["NGPUS_PER_NODE"] == "8"
    assert not any(k.startswith(("ASCEND", "HCCL", "VLLM_ASCEND")) for k in env)
    assert "CUDA_VISIBLE_DEVICES" not in env
    assert "VLLM_VERSION" not in env
    # Exercise shell expansion to inspect the actual argv delivered to Ray.
    capture = tmp_path / "capture.sh"
    capture.write_text('ray() { printf "%s\\n" "$@"; }; export -f ray\n'
                       'bash examples/cuda_operator/recipe_gpu.sh\n')
    result = subprocess.run(["bash", str(capture)], cwd=ROOT, env={**os.environ, **env}, text=True,
                            capture_output=True, check=True)
    argv = result.stdout.splitlines()
    assert "trainer.device=cuda" in argv
    assert "trainer.nnodes=2" in argv and "trainer.n_gpus_per_node=8" in argv
    assert not any("=npu" in arg or "fused_npu" in arg for arg in argv)
    text = script.read_text()
    assert "chunk_gated_delta_rule_implementation=fla" in text
    assert "causal_conv1d_implementation=fla" in text
    assert "actor_rollout_ref.rollout.agent.num_workers=4" in text
    assert "train_gpu.sh" in text and "trainer.total_training_steps=8" in text


@pytest.mark.parametrize("field,value", [("nnodes", 0), ("nnodes", True), ("device", "GPU"),
                                          ("train_devices", [4, 5, 6, 7]), ("expected_device", "")])
def test_invalid_cuda_topology_fails(config, field, value):
    config["resources"][field] = value
    with pytest.raises(ValueError):
        launch.validate(config)


@pytest.mark.parametrize("override", ["ASCEND_RT_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "HCCL_BUFFSIZE"])
def test_npu_or_ray_device_override_rejected(config, override):
    config["environment"][override] = "0"
    with pytest.raises(ValueError):
        launch.validate(config)


def test_gpu_batch_and_environment_rejected(config):
    config["training"]["rollouts_per_prompt"] = 3
    with pytest.raises(ValueError, match="batch"):
        launch.validate(config)
    config["training"]["rollouts_per_prompt"] = 4
    config["source_env"] = ["/usr/local/Ascend/set_env.sh"]
    with pytest.raises(ValueError, match="Ascend"):
        launch.validate(config)


def test_local_storage_pins_transfer_queue_to_control_node(config):
    config["resources"].update(local_storage=True, control_node_id="head",
                               node_ids=["head", "worker"])
    with pytest.raises(ValueError, match="control_node_resource"):
        launch.validate(config)
    config["resources"]["control_node_resource"] = "node:192.0.2.1"
    script = launch.render(config)
    assert "++transfer_queue.backend.SimpleStorage.required_node_resource=node:192.0.2.1" in script.read_text()
