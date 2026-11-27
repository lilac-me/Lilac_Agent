import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from examples.ascendc_operator import launch
from uni_agent.ascendc.telemetry import snapshot
from uni_agent.tasks.ascendc.managed import managed_judge_result
from uni_agent.tasks.ascendc.reward import score


@pytest.fixture
def platform_modules(monkeypatch):
    directory = Path(__file__).parents[3] / "examples/ascendc_operator/platform"
    monkeypatch.syspath_prepend(str(directory))
    monkeypatch.setenv("UNI_AGENT_T2A_RUN", "/unused")
    import serve_queue
    import run_managed_judge
    monkeypatch.setattr(serve_queue, "settings", lambda: {"max_cards": 4, "bu_id": 47, "bl_id": 3})
    monkeypatch.setattr(run_managed_judge, "settings", lambda: {"max_cards": 4, "bu_id": 47, "bl_id": 3})
    return serve_queue, run_managed_judge


def test_restarting_controller_reserves_unreleased_and_ambiguous_jobs(tmp_path, platform_modules, monkeypatch):
    service, _ = platform_modules
    uid = "a"*32; work = tmp_path / uid; work.mkdir()
    (work / "platform.json").write_text(json.dumps({"job_id": "original"}))
    assert service.unreleased_allocations(tmp_path) == {uid: "original"}
    (work / "released.json").write_text(json.dumps({"job_id": "unrelated"}))
    assert service.unreleased_allocations(tmp_path) == {uid: "original"}
    (work / "released.json").write_text(json.dumps({"job_id": "original"}))
    assert service.unreleased_allocations(tmp_path) == {}
    uid = "b"*32; work = tmp_path / uid; work.mkdir()
    (work / "creation-started").touch()
    raw = b"candidate"
    (work / "Add_impl.tar.gz").write_bytes(raw)
    env = {"UNI_AGENT_OP_NAME": "Add", "UNI_AGENT_WORKLOAD_SEED": "42",
           "POLAR_CANDIDATE_SHA256": hashlib.sha256(raw).hexdigest()}
    (work / "platform-request.json").write_text(json.dumps({"CustomJob": {"JobParam": {"Env": env}}}))
    monkeypatch.setattr(service, "bank", lambda *args: {"Jobs": [
        {"Name": "uni-polar-"+uid, "BuId": 47, "BlId": 3, "JobId": "already-created"}], "Total": 1})
    assert service.unresolved_submissions(tmp_path, {}) == set()
    assert json.loads((work / "platform.json").read_text())["job_id"] == "already-created"


def test_reattach_finalized_job_does_not_submit_again(tmp_path, platform_modules, monkeypatch):
    _, execution = platform_modules
    work = tmp_path / ("c"*32); work.mkdir()
    raw = b"unchanged source"
    (work / "Add_impl.tar.gz").write_bytes(raw)
    (work / "request.json").write_text("{}")
    (work / "platform.json").write_text(json.dumps({"job_id": "original", "seed": 42,
                                                    "sha256": hashlib.sha256(raw).hexdigest()}))
    (work / "result.json").write_text("{}")
    monkeypatch.setattr(execution, "bind_project", lambda *args: SimpleNamespace(archive="Add_impl.tar.gz"))
    calls = []
    def bank(*args):
        calls.append(args)
        return {"Job": {"Name": "uni-polar-"+work.name, "BuId": 47, "BlId": 3, "MerlinJobId": "same-run"}}
    monkeypatch.setattr(execution, "bank", bank)
    execution.execute(work, 42, 1, "uni-polar-"+work.name, None, None)
    assert calls == [("get", "--job-id", "original")]


def test_idle_controller_health_requires_an_authenticated_platform_call(tmp_path, platform_modules, monkeypatch):
    service, _ = platform_modules
    monkeypatch.setattr(service, "RUN", str(tmp_path))
    (tmp_path / "controller").mkdir()
    def expired(*args):
        raise service.LocalSessionUnavailable("expired test session")
    monkeypatch.setattr(service, "bank", expired)
    with pytest.raises(service.LocalSessionUnavailable):
        service.probe_platform_health()
    assert not (tmp_path / "controller/platform-health.json").exists()
    monkeypatch.setattr(service, "bank", lambda *args: {"Jobs": []})
    service.probe_platform_health()
    assert json.loads((tmp_path / "controller/platform-health.json").read_text())["reachable"] is True


def test_general_reward_checks_case_count_task_digest_and_infra():
    from polar.trajectory.evaluator.operator_reward import candidate_reward_from_metrics
    sha, task = "a"*64, "b"*64
    metrics = {"evaluated_candidate_sha256": sha, "ast_check_ok": True, "correctness_ok": False,
               "error_type": "correctness_failed", "cases_passed": 2, "cases_total": 5}
    record = {"candidate_sha256": sha, "task_sha256": task, "seed": 42, "metrics": metrics,
              "infrastructure_failure": False, "case_oks": [True, True, False, False, False],
              "ladder_reward": candidate_reward_from_metrics(metrics, "correctness_banded")}
    result = managed_judge_result(record, job_id="native", candidate_sha256=sha, seed=42,
                                  expected_cases=5, task_sha256=task)
    assert result.reward > 0 and result.extra_info["cases_total"] == 5
    with pytest.raises(ValueError, match="task"):
        managed_judge_result(record, job_id="native", candidate_sha256=sha, seed=42, expected_cases=5, task_sha256="c"*64)
    with pytest.raises(ValueError, match="report"):
        managed_judge_result(record, job_id="native", candidate_sha256=sha, seed=42, expected_cases=7, task_sha256=task)
    record["infrastructure_failure"] = True
    with pytest.raises(RuntimeError):
        managed_judge_result(record, job_id="native", candidate_sha256=sha, seed=42, expected_cases=5, task_sha256=task)


def test_recipe_has_normal_resume_chunk_loss_and_no_first_batch_replay(tmp_path):
    root = Path(__file__).parents[3]
    config = json.loads((root / "examples/ascendc_operator/train.example.json").read_text())
    config["run_dir"] = str(tmp_path)
    (tmp_path / "dataset-manifest.json").write_text("{}")
    script = launch.render(config, resume=tmp_path / "global_step_3")
    text = script.read_text()
    assert "GatewayAgentFramework" in text and "FirstBatchReplayFramework" not in text
    assert "trainer.resume_mode=resume_path" in text and "global_step_3" in text
    assert "cross_entropy_loss_implementation=chunk_loss" in text
    assert text.index("export PATH=") < text.index("source /usr/local/Ascend/")
    config["resources"]["context_parallel"] = 5
    with pytest.raises(ValueError, match="divisible"):
        launch.validate(config)


def test_live_metrics_and_per_step_reward_have_explicit_denominators(tmp_path):
    episode = tmp_path / "managed-episodes/episode"; episode.mkdir(parents=True)
    (episode / "final.json").write_text(json.dumps({"reward": .05, "cases_passed": 2, "cases_total": 5,
        "truncated": True, "stop_reason": "token_limit", "compile_ok": True, "skill_reads": ["translator"],
        "distinct_candidates": 2}))
    failed = tmp_path / "managed-queue/failed"; failed.mkdir(parents=True)
    (failed / "infrastructure-error.json").write_text("{}")
    candidate = {"cached": False, "score": .05, "compile_ok": True, "cases_passed": 2, "cases_total": 5}
    (episode / "feedback-01.json").write_text(json.dumps(candidate))
    (episode / "feedback-02.json").write_text(json.dumps({**candidate, "cached": True}))
    metrics = snapshot(tmp_path)["metrics"]
    assert metrics["reward_mean"] == .05 and metrics["infrastructure_failures"] == 1
    assert metrics["case_pass_rate"] == .4 and metrics["all_cases_passed"] == 0
    assert metrics["candidate_judgments"] == 1 and metrics["candidate_case_pass_rate"] == .4
    value = score(extra_info={"runner_reward_info": {"reward": .05, "metrics": {},
                  "reward_context": {"cases_total": 5, "cases_passed": 2, "compile_ok": True, "judge_seconds": 12}}})
    assert value["case_pass_rate"] == .4 and value["compile_ok"] == 1 and value["judge_seconds"] == 12
