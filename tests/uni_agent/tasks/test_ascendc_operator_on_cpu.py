"""Contract checks across the external sandbox, the native task and the training reward."""

import asyncio
from pathlib import Path

import httpx
import pytest

from examples.ascendc_operator.prepare_data import convert
from uni_agent.tasks import TaskConfigResolver, get_task
from uni_agent.tasks.ascendc.reward import score
from uni_agent.tasks.ascendc.task import _judge_result

CONFIG = Path(__file__).resolve().parents[3] / "examples/ascendc_operator/task_config.yaml"
ROW = {"metadata": {"op_name": "1_Add", "operator_backend": "ascendc"},
       "prompt": [{"role": "user", "content": "Implement the addition operator."}]}


def make_task(**options):
    sample = convert(ROW, 0)["extra_info"]["tools_kwargs"]["task"]
    config = TaskConfigResolver.from_file(str(CONFIG)).resolve(
        {**sample, "prompt": ROW["prompt"], **options},
        runtime_model={"base_url": "http://gateway/sessions/test/v1", "model_name": "policy"},
    )
    return get_task(config)


def result(task_id, *, correct=True, reward=0.95):
    evaluation = {"strategy": "operator_judge", "op_name": "1_Add", "reward_scheme": "correctness_banded",
                  "outcome_reward": reward, "metrics": {"correctness_ok": correct}, "speedup_vs_torch": 1.0}
    trajectory = {"status": "COMPLETED", "traces": [],
                  "metadata": {"external_trajectory_owner": "uni_agent", "evaluation": evaluation}}
    session = {"task_id": task_id, "status": "COMPLETED", "session_id": "polar-test", "trajectory": trajectory}
    return {"task_id": task_id, "status": "completed", "results": [session]}


@pytest.mark.parametrize(("correct", "reward"), [(True, 0.95), (False, 0.0), (False, 0.075)])
def test_terminal_scores(correct, reward):
    outcome = _judge_result(result("id", correct=correct, reward=reward), "id", "1_Add")
    assert outcome.finished and outcome.accuracy == float(correct)
    report = score(extra_info={"runner_reward_info": {"reward": outcome.reward, "metrics": {"acc": outcome.accuracy},
                                                       "reward_context": outcome.extra_info}})
    assert report == {"acc": float(correct), "score": reward, "speedup_vs_torch": 1.0, "truncated": 0.0}


@pytest.mark.parametrize("failure", ["wrong_id", "judge_error", "triton", "invalid_reward", "no_correctness", "route"])
def test_invalid_judgment(failure):
    status = result("id")
    session = status["results"][0]
    meta = session["trajectory"]["metadata"]
    if failure == "wrong_id":
        session["task_id"] = "another task"
    elif failure == "judge_error":
        session["status"] = "ERROR"
    elif failure == "triton":
        meta["evaluation"]["strategy"] = "other"
    elif failure == "invalid_reward":
        meta["evaluation"]["outcome_reward"] = 0.1
    elif failure == "no_correctness":
        del meta["evaluation"]["metrics"]["correctness_ok"]
    else:
        del meta["external_trajectory_owner"]
    with pytest.raises(RuntimeError):
        _judge_result(status, "id", "1_Add")


@pytest.mark.parametrize("reason", ["agent_max_turns_exceeded", "agent_time_budget_exceeded",
                                    "agent_context_limit_exceeded", "agent_output_limit_exceeded",
                                    "pipeline_budget_exceeded"])
def test_preserve_budget_cutoff_and_independent_score(reason):
    status = result("id", correct=False, reward=0.03)
    status["results"][0]["trajectory"]["metadata"]["termination_reason"] = reason
    outcome = _judge_result(status, "id", "1_Add")
    assert not outcome.finished and outcome.extra_info["truncated"]
    assert outcome.extra_info["stop_reason"] == reason and outcome.reward == 0.03
    stats = score(extra_info={"runner_reward_info": {"reward": outcome.reward, "metrics": {},
                                                      "reward_context": outcome.extra_info}})
    assert stats["truncated"] == 1.0 and stats["score"] == 0.03


def test_reject_unsafe_operator():
    with pytest.raises(ValueError):
        convert({**ROW, "metadata": {"op_name": "../not-an-operator"}}, 0)


@pytest.mark.asyncio
@pytest.mark.parametrize("stop", ["deadline", "cancel"])
async def test_cancel_one_polar_task(monkeypatch, stop):
    submitted = asyncio.Event()
    requests = []
    client_cls = httpx.AsyncClient

    def handle(req):
        import json

        data = json.loads(req.content) if req.content else {}
        requests.append((req.url.path, data))
        if req.url.path.endswith("/submit"):
            submitted.set()
            return httpx.Response(200, json={"task_id": data["task_id"]})
        return httpx.Response(200, json={"status": "running"})

    monkeypatch.setenv("UNI_AGENT_POLAR_URL", "http://polar")
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: client_cls(transport=httpx.MockTransport(handle), **kw))
    job = asyncio.create_task(make_task(wait_seconds=0.05 if stop == "deadline" else 30).run())
    await asyncio.wait_for(submitted.wait(), 2)
    if stop == "cancel":
        job.cancel()
    with pytest.raises((asyncio.TimeoutError, asyncio.CancelledError)):
        await job
    task_id = requests[0][1]["task_id"]
    assert requests[-1] == ("/rollout/admin/tasks/cancel", {"task_ids": [task_id], "reason": "policy_cutoff"})
