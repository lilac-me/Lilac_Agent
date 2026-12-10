"""One-time initial-batch recovery; subsequent batches use fresh agent runs."""
import json
import logging
import os
from pathlib import Path

from uni_agent.framework.framework import GatewayAgentFramework
from uni_agent.gateway.session.types import Trajectory
from examples.cuda_operator.recovery import load_bundle, signature

logger = logging.getLogger(__name__)


class InitialBatchRecoveryFramework(GatewayAgentFramework):
    @classmethod
    def from_config(cls, *, config, **kwargs):
        if config.trainer.resume_mode != "disable":
            raise ValueError("Initial rollout recovery cannot be combined with checkpoint resume")
        instance = super().from_config(config=config, **kwargs)
        instance._recovery_manifest, instance._saved = load_bundle(
            os.environ["UNI_AGENT_INITIAL_ROLLOUT_RECOVERY"],
            model_path=config.actor_rollout_ref.model.path,
            dataset_path=Path(os.environ["UNI_AGENT_T2A_RUN"]) / "train.parquet")
        instance._recovery_used = False
        instance._recovery_active = False
        return instance

    async def _run_batch_rollouts(self, prompts, *, global_steps, partition_id, num_sessions=1):
        if partition_id == "train" and global_steps == 1:
            if self._recovery_used:
                raise ValueError("Initial batch recovery was already consumed")
            expected = []
            for index in range(len(prompts)):
                sample = self._extract_sample_fields(prompts=prompts, sample_index=index)
                key = signature(sample["raw_prompt"], sample["tools_kwargs"]["task"]["metadata"])
                expected.extend((key, session) for session in range(sample.get("__rollout_n__", num_sessions)))
            if len(set(expected)) != len(expected) or set(expected) != set(self._saved):
                raise ValueError("Current prompt/seed batch differs from saved initial rollouts")
            self._recovery_used = True
            self._recovery_active = True
            try:
                return await super()._run_batch_rollouts(prompts, global_steps=global_steps,
                                                        partition_id=partition_id, num_sessions=num_sessions)
            finally:
                self._recovery_active = False
        return await super()._run_batch_rollouts(prompts, global_steps=global_steps,
                                                partition_id=partition_id, num_sessions=num_sessions)

    async def _run_agent_episode_with_concurrency_limit(self, **kwargs):
        if not self._recovery_active:
            return await super()._run_agent_episode_with_concurrency_limit(**kwargs)
        sample = kwargs["sample_fields"]
        key = (signature(sample["raw_prompt"], sample["tools_kwargs"]["task"]["metadata"]),
               kwargs["session_index"])
        saved = self._saved.pop(key)
        row, final, entry = saved["row"], saved["final"], saved["entry"]
        context = {key: value for key, value in final.items() if key != "reward"}
        extra = {key: row[key] for key in ("num_coalesced_requests", "rollback_count",
                 "rollback_dropped_trainable_tokens_total", "materialization_reason") if row.get(key) is not None}
        extra.update(min_global_steps=0, max_global_steps=0,
                     runner_reward_info={"reward": final["reward"],
                                         "metrics": {"acc": row["reward_metrics"]["acc"]},
                                         "reward_context": context})
        trajectory = Trajectory(**saved["arrays"], finished=row["finished"],
                                num_turns=row["num_turns"], reward_score=row["reward_score"],
                                reward_metrics=row["reward_metrics"], extra_fields=extra)
        receipt = {"source_job": self._recovery_manifest["source_job"],
                   "source_session": entry["source_session"], "arrays_sha256": entry["arrays_sha256"],
                   "target_uid": str(sample["uid"]), "target_sample_index": kwargs["sample_index"],
                   "target_session_index": kwargs["session_index"], "global_steps": 1,
                   "source_optimizer_steps": 0, "reward": row["reward_score"]}
        directory = Path(self._log_dir) / "step_1" / entry["source_session"]
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "recovery-receipt.json").write_text(json.dumps(receipt, indent=2))
        logger.info("Recovered initial rollout from %s: %s", receipt["source_job"], receipt["source_session"])
        return [trajectory], sample
