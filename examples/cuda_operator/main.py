"""Keep the CUDA training driver beside its local queue and checkpoint collector."""
import os

import hydra
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

from verl.trainer.main_ppo import TaskRunnerV1, run_ppo
from verl.trainer.ppo.utils import need_critic, need_reference_policy
from verl.utils.config import validate_config


@hydra.main(config_path="pkg://verl.trainer.config", config_name="ppo_trainer", version_base=None)
def main(config):
    if not config.trainer.use_v1 or config.trainer.device != "cuda":
        raise ValueError("This entrypoint requires the CUDA v1 trainer")
    validate_config(config=config, use_reference_policy=need_reference_policy(config), use_critic=need_critic(config))
    node_id = os.getenv("UNI_AGENT_CONTROL_NODE_ID")
    runner = TaskRunnerV1
    if node_id:
        if config.global_profiler.tool == "nsys":
            raise ValueError("Local storage driver placement does not support the nsys controller override")
        runner = runner.options(scheduling_strategy=NodeAffinitySchedulingStrategy(node_id=node_id, soft=False))
    run_ppo(config, runner)


if __name__ == "__main__":
    main()
