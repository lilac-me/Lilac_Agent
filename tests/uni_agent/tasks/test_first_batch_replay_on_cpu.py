import asyncio
import json
from pathlib import Path

import numpy as np
import pytest

from examples.ascendc_operator.replay_first_batch import (
    FirstBatchReplayFramework,
    load_replay_trajectories,
    sha256,
)
from uni_agent.framework.framework import GatewayAgentFramework


@pytest.fixture
def record(tmp_path):
    source = tmp_path / "source.tar.gz"
    source.write_bytes(b"test source archive")
    meta = tmp_path / "trajectory.json"
    meta.write_text(json.dumps({"session_id": "original-session", "trajectories": [{
        "prompt_len": 2, "response_len": 3, "model_token_count": 2, "reward_score": .09,
        "reward_metrics": {"acc": 0.0}, "finished": False, "num_turns": 2,
    }]}))
    final = tmp_path / "final.json"
    final.write_text(json.dumps({"session_id": "original-session", "reward": .09,
                                 "truncated": True, "candidate_sha256": sha256(source)}))
    archive = tmp_path / "trajectory.npz"
    np.savez_compressed(archive, traj0_prompt_ids=np.array([10, 11]),
                        traj0_response_ids=np.array([12, 13, 14]),
                        traj0_response_mask=np.array([1, 0, 1]),
                        traj0_response_logprobs=np.array([-.3, 0, -.7], dtype=np.float32))
    r = {"session_id": "original-session", "metadata": str(meta), "archive": str(archive),
         "final": str(final), "source_archive": str(source), "seed": 123}
    r["files"] = {str(p): sha256(p) for p in [meta, archive, final, source]}
    return r


def test_exact_policy_tokens_and_truncation_are_preserved(record):
    [traj] = load_replay_trajectories(record)
    assert traj.prompt_ids == [10, 11]
    assert traj.response_ids == [12, 13, 14]
    assert traj.response_mask == [1, 0, 1]
    with np.load(record["archive"], allow_pickle=False) as source:
        np.testing.assert_array_equal(np.array(traj.response_logprobs, dtype=np.float32), source["traj0_response_logprobs"])
    assert traj.reward_score == .09 and traj.finished is False
    assert traj.extra_fields["min_global_steps"] == traj.extra_fields["max_global_steps"] == 0


def test_altered_archive_is_rejected(record):
    Path(record["archive"]).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="artifact changed"):
        load_replay_trajectories(record)


def test_failed_session_cannot_produce_fake_trajectory():
    with pytest.raises(RuntimeError, match="Preserved source runner failure"):
        load_replay_trajectories({"files": {}, "failed": True, "failure_reason": "missing argument"})


def test_only_first_step_reuses_data_and_checks_seed(record, monkeypatch):
    instance = object.__new__(FirstBatchReplayFramework)
    instance._first_batch_replay = {"source_job": "original", "sessions": {"0:0": record}}
    args = dict(global_steps=1, sample_index=0, session_index=0,
                sample_fields={"tools_kwargs": {"task": {"metadata": {"gelu_seed": 123}}}})
    result = asyncio.run(instance._run_agent_episode_with_concurrency_limit(**args))
    assert len(result[0]) == 1
    args["sample_fields"]["tools_kwargs"]["task"]["metadata"]["gelu_seed"] = 456
    with pytest.raises(ValueError, match="sample mismatch"):
        asyncio.run(instance._run_agent_episode_with_concurrency_limit(**args))
    async def live(self, **kwargs):
        return "live-generation"
    monkeypatch.setattr(GatewayAgentFramework, "_run_agent_episode_with_concurrency_limit", live)
    args["global_steps"] = 2
    assert asyncio.run(instance._run_agent_episode_with_concurrency_limit(**args)) == "live-generation"
