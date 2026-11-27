"""Optional CPU integration with a checkout of the deployed Polar implementation."""

import json
import os
import subprocess
import sys
from pathlib import Path

import httpx
import pytest
import yaml

from examples.ascendc_operator.prepare_topology import bind_topology
from tests.uni_agent.support import FakeTokenizer, SequencedBackend
from tests.uni_agent.tasks.test_ascendc_operator_on_cpu import CONFIG, ROW
from uni_agent.framework.task_runner import run_task
from uni_agent.gateway.config import GatewayActorConfig
from uni_agent.gateway.gateway import _GatewayActor


@pytest.mark.asyncio
async def test_bound_polar_profile_and_native_gateway(tmp_path, monkeypatch):
    root = os.environ.get("ASCENDC_POLAR_ROOT")
    if not root:
        pytest.skip("Set ASCENDC_POLAR_ROOT and add its src directory to PYTHONPATH")
    from polar.config import TopologyConfig
    from polar.gateway.node import GatewayNodeManager
    from polar.rollout.models import OperatorSampleRequest, SessionResult
    from polar.rollout.operator_profile import expand_operator_sample_request
    from polar.trajectory.models import CompletionSession
    from polar.trajectory.registry import default_builder_registry, default_evaluator_registry

    repo = Path(root).resolve()
    deploy = repo / "deploy/ascend_operator"
    source = yaml.safe_load((deploy / "profile.t2a.yaml").read_text())
    source["paths"]["output_dir"] = str(tmp_path / "out")
    source["paths"]["effective_topology"] = str(tmp_path / "rendered.yaml")
    source["operator_runtime"]["task_assets_dir"] = str(tmp_path)
    (tmp_path / "1_Add.py").touch()
    (tmp_path / "1_Add.json").write_text("{}")
    profile = tmp_path / "profile.yaml"
    profile.write_text(yaml.safe_dump(source))
    subprocess.run([sys.executable, deploy / "tools/load_polar_profile.py", "--repo-root", repo, "--profile", profile],
                   stdout=subprocess.DEVNULL, check=True)
    original = yaml.safe_load((tmp_path / "rendered.yaml").read_text())
    topology = bind_topology(original, tmp_path, "operator_npu")
    bundle = tmp_path / "skill-bundle"
    (bundle / "example").mkdir(parents=True)
    (bundle / "example" / "SKILL.md").write_text("example skill")
    (bundle / "manifest.json").write_text(json.dumps({"commit": "123", "skills": {"example": {"description": "example"}}}))
    bound = bind_topology(original, tmp_path, "operator_npu", bundle)
    probe = OperatorSampleRequest(task_id="skill-test", instruction="Build the operator", profile="uni_agent_ascendc",
                                  sample={"op_name": "1_Add"}, metadata={"uni_agent_endpoint": "http://gateway",
                                                                       "uni_agent_model": "train-policy"})
    augmented = expand_operator_sample_request(probe, TopologyConfig.model_validate(bound).rollout)
    base = expand_operator_sample_request(probe, TopologyConfig.model_validate(topology).rollout)
    assert augmented.evaluator == base.evaluator
    assert augmented.runtime.eval_prepare == base.runtime.eval_prepare
    assert augmented.runtime.prepare[-1].source == str(bundle / "example")
    assert augmented.runtime.prepare[-1].target.endswith("/.claude/skills/example")
    rollout = TopologyConfig.model_validate(topology).rollout
    backend = SequencedBackend(["candidate"])
    gateway = _GatewayActor(GatewayActorConfig(tokenizer=FakeTokenizer()), backend)
    gateway._server_base_url = "http://gateway"
    session = await gateway.create_session("operator-session", sampling_params={"logprobs": True})
    real_client = httpx.AsyncClient
    replies = {}

    async def polar_transport(req):
        if req.url.path.endswith("/submit"):
            task = expand_operator_sample_request(OperatorSampleRequest.model_validate_json(req.content), rollout)
            assert task.agent.model_name == "train-policy" and task.evaluator.refresh_runtime
            assert task.agent.settings["operator_completion_guard"]["generation_max"] == 40
            assert task.evaluator.config["submission_candidates"][0].endswith(".best.tar.gz")
            assert task.runtime.kwargs["ascend"]["lock_dir"] == task.evaluator.runtime.kwargs["ascend"]["lock_dir"]
            for actions in (task.runtime.prepare, task.evaluator.runtime.eval_prepare):
                assert {a.source for a in actions if a.type == "upload_file"} == {
                    str(tmp_path / "1_Add.py"), str(tmp_path / "1_Add.json")
                }
            async with real_client(transport=httpx.ASGITransport(app=gateway._app)) as llm:
                reply = await llm.post(task.agent.env["ANTHROPIC_BASE_URL"] + "/v1/messages",
                                       json={"model": task.agent.model_name, "max_tokens": 32, "messages": ROW["prompt"]})
                reply.raise_for_status()
            shell = await default_builder_registry().create(task.builder).build(CompletionSession(session_id="polar"))
            evaluator = default_evaluator_registry().create(task.evaluator)
            # Only device measurements and model output are synthetic. Scoring, rendering and tokenization are real.
            evaluation = evaluator._scored({"success": True, "correctness_ok": True, "ast_check_ok": True,
                                            "perf_data": {"speedup_vs_torch": 2.0}}, tmp_path)
            trajectory = GatewayNodeManager._merge_eval_result(shell, evaluation, task.evaluator)
            judged = SessionResult(task_id=task.task_id, session_id="polar", status=trajectory.status, trajectory=trajectory)
            replies[task.task_id] = judged.model_dump(mode="json")
            return httpx.Response(200, json={"task_id": task.task_id})
        task_id = req.url.path.rsplit("/", 1)[-1]
        return httpx.Response(200, json={"task_id": task_id, "status": "completed", "results": [replies[task_id]]})

    monkeypatch.setenv("UNI_AGENT_POLAR_URL", "http://polar")
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real_client(transport=httpx.MockTransport(polar_transport), **kw))
    outcome = await run_task(session=session, task_config_path=str(CONFIG), raw_prompt=ROW["prompt"],
                             tools_kwargs={"task": {"name": "ascendc_operator", "metadata": {"op_name": "1_Add"}}},
                             model_name="train-policy")
    trajectories = await gateway.finalize_session(session.session_id)
    assert outcome.reward == pytest.approx(0.98) and outcome.accuracy == 1 and outcome.finished
    assert len(trajectories) == 1
    trace = trajectories[0]
    assert trace.response_ids == list(map(ord, "candidate"))
    assert trace.response_mask == [1] * len(trace.response_ids)
    assert trace.response_logprobs == pytest.approx([-0.1] * len(trace.response_ids))
