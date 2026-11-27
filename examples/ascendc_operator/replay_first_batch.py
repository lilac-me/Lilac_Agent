"""Resume a pre-update failure using the gateway's exact finalized trajectories.

Only step one is replayed, with the identical initial policy and dataset. Later
steps use live agent rollouts. Missing/failed sessions stay failures; no tokens,
log probabilities or rewards are synthesized for them.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
from pathlib import Path

import numpy as np

from uni_agent.framework.framework import GatewayAgentFramework
from uni_agent.gateway.session.types import Trajectory

logger = logging.getLogger(__name__)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_replay_trajectories(record):
    for name, expected in record["files"].items():
        if sha256(name) != expected:
            raise ValueError(f"Replay artifact changed: {name}")
    if record.get("failed"):
        raise RuntimeError("Preserved source runner failure: " + record["failure_reason"])
    meta = json.loads(Path(record["metadata"]).read_text())
    final = json.loads(Path(record["final"]).read_text())
    if meta["session_id"] != record["session_id"] or final["session_id"] != record["session_id"]:
        raise ValueError("Replay final judgment/session mismatch")
    if sha256(record["source_archive"]) != final["candidate_sha256"]:
        raise ValueError("Replay source does not match independent final judgment")
    trajectories = []
    with np.load(record["archive"], allow_pickle=False) as arrays:
        for i, item in enumerate(meta["trajectories"]):
            prefix = f"traj{i}_"
            prompt = arrays[prefix + "prompt_ids"]
            response = arrays[prefix + "response_ids"]
            mask = arrays[prefix + "response_mask"]
            logprobs = arrays[prefix + "response_logprobs"]
            if (len(prompt) != item["prompt_len"] or len(response) != item["response_len"]
                    or len(response) != len(mask) or len(mask) != len(logprobs)
                    or not np.isfinite(logprobs).all() or not np.isin(mask, [0, 1]).all()
                    or int(mask.sum()) != item["model_token_count"] or not mask.sum()
                    or len(prompt) + len(response) > 262144
                    or item.get("has_routed_experts")):
                raise ValueError("Replay token arrays failed validation")
            if not math.isclose(float(item["reward_score"]), float(final["reward"]), abs_tol=1e-6):
                raise ValueError("Replay reward does not match final judgment")
            if final.get("truncated") and item["finished"] is not False:
                raise ValueError("Replay lost its truncation flag")
            trajectories.append(Trajectory(
                prompt_ids=prompt.tolist(), response_ids=response.tolist(), response_mask=mask.tolist(),
                response_logprobs=logprobs.tolist(), finished=item["finished"],
                reward_score=item["reward_score"], reward_metrics=item["reward_metrics"],
                num_turns=item["num_turns"], extra_fields={
                    "materialization_reason": item.get("materialization_reason"),
                    # Initial policy, before the first optimizer update.
                    "min_global_steps": 0, "max_global_steps": 0,
                    "replayed_session_id": record["session_id"],
                    "replay_source_archive_sha256": record["files"][record["archive"]],
                },
            ))
    if not trajectories:
        raise ValueError("Replay session has no finalized trajectories")
    return trajectories


class FirstBatchReplayFramework(GatewayAgentFramework):
    @classmethod
    def from_config(cls, *, config, **kwargs):
        manifest = json.loads(Path(os.environ["UNI_AGENT_FIRST_BATCH_REPLAY"]).read_text())
        if config.trainer.resume_mode != "disable":
            raise ValueError("First-batch replay requires the unchanged initial policy")
        if str(config.actor_rollout_ref.model.path) != manifest["initial_model"]:
            raise ValueError("Replay initial model path changed")
        for path, expected in manifest["config_files"].items():
            if sha256(path) != expected:
                raise ValueError(f"Replay source configuration changed: {path}")
        for path, stat in manifest["weight_files"].items():
            actual = Path(path).stat()
            if [actual.st_size, actual.st_mtime_ns] != stat:
                raise ValueError(f"Replay initial weight file changed: {path}")
        if int(config.actor_rollout_ref.rollout.n) != 4 or int(config.data.train_batch_size) != 3:
            raise ValueError("Replay requires the original 3 x 4 batch grouping")
        obj = super().from_config(config=config, **kwargs)
        obj._first_batch_replay = manifest
        return obj

    async def _run_agent_episode_with_concurrency_limit(self, **kwargs):
        if kwargs["global_steps"] != 1:
            return await super()._run_agent_episode_with_concurrency_limit(**kwargs)
        sample, session = kwargs["sample_index"], kwargs["session_index"]
        record = self._first_batch_replay["sessions"][f"{sample}:{session}"]
        fields = kwargs["sample_fields"]
        actual_seed = fields["tools_kwargs"]["task"]["metadata"]["gelu_seed"]
        if int(actual_seed) != int(record["seed"]):
            raise ValueError(f"Replay dataloader sample mismatch at sample {sample}")
        trajectories = load_replay_trajectories(record)
        logger.info("Reusing exact finalized gateway trajectory %s for step 1; source job=%s",
                    record["session_id"], self._first_batch_replay["source_job"])
        return trajectories, fields
