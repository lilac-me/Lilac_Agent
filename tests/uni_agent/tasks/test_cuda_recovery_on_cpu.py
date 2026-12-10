import json

import numpy as np
import pytest

from examples.cuda_operator.recovery import digest, load_bundle, signature


@pytest.fixture
def bundle(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    (model / "model.safetensors").write_bytes(b"fixture weights")
    dataset = tmp_path / "train.parquet"
    dataset.write_bytes(b"fixture dataset")
    row = dict(prompt_len=2, response_len=3, model_token_count=2, has_routed_experts=False,
               has_logprobs=True, reward_score=0.7, finished=False, num_turns=2,
               reward_metrics={"acc": 1.0})
    (tmp_path / "trajectory.json").write_text(json.dumps(dict(
        session_id="saved", num_trajectories=1, trajectories=[row])))
    (tmp_path / "final.json").write_text(json.dumps(dict(session_id="saved", reward=0.7)))
    np.savez_compressed(tmp_path / "trajectory.npz", traj0_prompt_ids=np.array([10, 20], dtype=np.int32),
                        traj0_response_ids=np.array([30, 40, 50], dtype=np.int32),
                        traj0_response_mask=np.array([1, 0, 1], dtype=np.int8),
                        traj0_response_logprobs=np.array([-0.1, 0, -0.2], dtype=np.float32))
    entry = dict(sample_signature=signature([{"role": "user", "content": "task"}], {"seed": 1}),
                 session_index=0, source_session="saved", meta="trajectory.json",
                 arrays="trajectory.npz", final="final.json")
    for field in ("meta", "arrays", "final"):
        entry[field + "_sha256"] = digest(tmp_path / entry[field])
    manifest = dict(schema_version=1, source_optimizer_steps=0, source_step=1, weight_version=0,
                    model_path=str(model), model_files={"model.safetensors": digest(model / "model.safetensors")},
                    dataset_sha256=digest(dataset), expected_sessions=1, entries=[entry])
    path = tmp_path / "manifest.json"
    def write():
        path.write_text(json.dumps(manifest))
        return load_bundle(path, model_path=model, dataset_path=dataset)
    return tmp_path, manifest, write


def test_recovery_preserves_original_tokens_mask_logprobs_and_reward(bundle):
    _, _, load = bundle
    _, rows = load()
    row = next(iter(rows.values()))
    assert row["arrays"]["response_ids"] == [30, 40, 50]
    assert row["arrays"]["response_mask"] == [1, 0, 1]
    assert row["arrays"]["response_logprobs"] == np.array([-0.1, 0, -0.2], dtype=np.float32).tolist()
    assert row["row"]["reward_score"] == 0.7


@pytest.mark.parametrize("field,value", [("source_optimizer_steps", 1), ("source_step", 2), ("weight_version", 1)])
def test_updated_policy_cannot_replay_initial_batch(bundle, field, value):
    _, manifest, load = bundle
    manifest[field] = value
    with pytest.raises(ValueError, match="original policy"):
        load()


@pytest.mark.parametrize("relative", ["trajectory.npz", "model/model.safetensors", "train.parquet"])
def test_changed_inputs_fail_closed(bundle, relative):
    root, _, load = bundle
    (root / relative).write_bytes(b"changed")
    with pytest.raises(ValueError):
        load()


def test_reward_must_match_independent_final(bundle):
    root, manifest, load = bundle
    path = root / "final.json"
    path.write_text(json.dumps(dict(session_id="saved", reward=0.8)))
    manifest["entries"][0]["final_sha256"] = digest(path)
    with pytest.raises(ValueError, match="reward differs"):
        load()


def test_duplicate_sessions_fail(bundle):
    _, manifest, load = bundle
    manifest["entries"].append(dict(manifest["entries"][0]))
    with pytest.raises(ValueError, match="Duplicate"):
        load()


def test_seed_and_prompt_change_identity():
    prompt = [{"role": "user", "content": "task"}]
    assert signature(prompt, {"seed": 1}) != signature(prompt, {"seed": 2})
    assert signature(prompt, {"seed": 1}) != signature([], {"seed": 1})


def test_framework_consumes_initial_batch_once_and_then_generates_fresh(bundle, monkeypatch):
    import asyncio
    from examples.cuda_operator.recovery_framework import InitialBatchRecoveryFramework
    from uni_agent.framework.framework import GatewayAgentFramework

    root, _, load = bundle
    manifest, entries = load()
    framework = object.__new__(InitialBatchRecoveryFramework)
    framework._recovery_manifest = {**manifest, "source_job": "failed-before-update"}
    framework._saved = entries
    framework._recovery_used = framework._recovery_active = False
    framework._log_dir = str(root / "logs")
    sample = dict(uid="new-uid", raw_prompt=[{"role": "user", "content": "task"}],
                  tools_kwargs={"task": {"metadata": {"seed": 1}}})
    monkeypatch.setattr(framework, "_extract_sample_fields", lambda **_: sample)
    async def run_batch(self, prompts, **kwargs):
        return await self._run_agent_episode_with_concurrency_limit(
            sample_fields=sample, sample_index=0, session_index=0,
            global_steps=kwargs["global_steps"], sampling_params={})
    async def fresh(self, **kwargs):
        return "fresh-agent-run"
    monkeypatch.setattr(GatewayAgentFramework, "_run_batch_rollouts", run_batch)
    monkeypatch.setattr(GatewayAgentFramework, "_run_agent_episode_with_concurrency_limit", fresh)
    result = asyncio.run(framework._run_batch_rollouts([sample], global_steps=1, partition_id="train"))
    assert result[0][0].response_ids == [30, 40, 50]
    assert result[0][0].extra_fields["min_global_steps"] == 0
    assert not framework._saved
    assert (root / "logs/step_1/saved/recovery-receipt.json").exists()
    with pytest.raises(ValueError, match="already consumed"):
        asyncio.run(framework._run_batch_rollouts([sample], global_steps=1, partition_id="train"))
    assert asyncio.run(framework._run_batch_rollouts([sample], global_steps=2, partition_id="train")) == "fresh-agent-run"


def test_framework_rejects_different_prompt_before_consuming(bundle, monkeypatch):
    import asyncio
    from examples.cuda_operator.recovery_framework import InitialBatchRecoveryFramework

    _, _, load = bundle
    _, entries = load()
    framework = object.__new__(InitialBatchRecoveryFramework)
    framework._saved, framework._recovery_used = entries, False
    sample = dict(raw_prompt=[], tools_kwargs={"task": {"metadata": {"seed": 2}}})
    monkeypatch.setattr(framework, "_extract_sample_fields", lambda **_: sample)
    with pytest.raises(ValueError, match="differs"):
        asyncio.run(framework._run_batch_rollouts([sample], global_steps=1, partition_id="train"))
    assert len(framework._saved) == 1 and framework._recovery_used is False
