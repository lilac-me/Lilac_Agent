import ast
import asyncio
import io
import hashlib
import json
import os
from pathlib import Path
import tarfile
from types import SimpleNamespace

import pytest

from uni_agent.ascendc.assets import case_sidecars, reference_source
from uni_agent.ascendc.dataset import discover, load_task, records, rl_row, sft_records, split_tasks, verify_task
from uni_agent.ascendc.project import Project, bind_project, current_project


def make_task(tmp_path, name="Add", count=3):
    path = tmp_path / name
    path.mkdir()
    definition = {"name": name, "axes": {}, "inputs": {"x": {}, "scale": {}}, "outputs": {"y": {}},
                  "reference": "import torch\ndef run(x, scale=1.0):\n    return x * scale\n"}
    (path / "definition.json").write_text(json.dumps(definition))
    cases = [{"uuid": f"case-{i}", "inputs": {"x": {"type": "random", "shape": [i+1], "dtype": "float32"},
                                              "scale": {"type": "scalar", "value": 2.5}},
              "tolerance": {"max_atol": .001, "max_rtol": .001}} for i in range(count)]
    (path / "workload.jsonl").write_text("\n".join(map(json.dumps, cases)))
    return load_task(path, tmp_path)


def test_real_pinned_repository_renders_without_executing_references():
    root = os.environ.get("ASCENDC_KERNELGEN_ROOT")
    if not root:
        pytest.skip("Set ASCENDC_KERNELGEN_ROOT to run full dataset validation")
    tasks = discover(root)
    assert len(tasks) >= 100
    for task in tasks:
        ast.parse(reference_source(task))
        assert len(list(case_sidecars(task))) == task["cases_total"]
    train, val = split_tasks(tasks)
    assert {t["op_name"] for t in train}.isdisjoint(t["op_name"] for t in val)


def test_rl_metadata_seed_case_count_and_no_target_leak(tmp_path):
    task = make_task(tmp_path)
    row = rl_row(task, 42)
    metadata = row["extra_info"]["tools_kwargs"]["task"]["metadata"]
    assert metadata["cases_total"] == 3 and metadata["workload_seed"] == 42
    assert "output" not in row and "solution" not in row
    sidecar = list(case_sidecars(task))[0]
    assert sidecar["inputs"][1] == {"name": "scale", "type": "attr", "value": 2.5}
    with pytest.raises(ValueError, match="seed"):
        rl_row(task, True)
    task["workloads"][0]["tolerance"]["max_atol"] = 1
    with pytest.raises(ValueError, match="digest"):
        verify_task(task)


@pytest.mark.parametrize("missing_first", [True, False])
def test_optional_scalar_is_not_rendered_as_tensor(tmp_path, missing_first):
    from uni_agent.ascendc.dataset import canonical, digest
    task = make_task(tmp_path, count=2)
    task["workloads"][0 if missing_first else 1]["inputs"].pop("scale")
    task["task_sha256"] = digest(canonical({k: v for k, v in task.items() if k != "task_sha256"}))
    cases = list(case_sidecars(task))
    assert cases[0 if missing_first else 1]["inputs"][1] == {"name": "scale", "type": "attr", "value": None}
    polar = os.environ.get("ASCENDC_POLAR_ROOT")
    if polar:
        import runpy
        parser = runpy.run_path(str(Path(polar) / "operator_runtime_t2a/runtime/prepare_operator_workdir.py"))
        sidecar = tmp_path / "cases.json"
        sidecar.write_text("\n".join(map(json.dumps, cases)))
        assert parser["_json_param_kinds"](sidecar)["scale"] == "float?"


def test_lfs_json_arrays_jsonl_and_sft_do_not_become_rl(tmp_path):
    data = {"instruction": "implement", "input": "reference", "output": "OLD ANSWER"}
    path = tmp_path / "data.json"
    path.write_text(json.dumps([data]))
    assert list(sft_records(path, "alpaca")) == [data]
    path.write_text(json.dumps(data)+"\n"+json.dumps(data)+"\n")
    assert len(list(records(path))) == 2
    with pytest.raises(ValueError, match="messages"):
        list(sft_records(path, "agent"))
    path.write_text("version https://git-lfs.github.com/spec/v1\noid sha256:abcd\nsize 10\n")
    with pytest.raises(ValueError, match="Git LFS pointer"):
        list(records(path))
    with pytest.raises(ValueError, match="SFT records"):
        discover(tmp_path)


def test_keyword_defaults_and_camelcase_reference_binding(tmp_path):
    task = make_task(tmp_path)
    task["definition"]["inputs"] = {"groupList": {}}
    task["definition"]["reference"] = "import torch\ndef run(group_list, *, extra=None):\n    return group_list\n"
    from uni_agent.ascendc.dataset import canonical, digest
    task["task_sha256"] = digest(canonical({k: v for k, v in task.items() if k != "task_sha256"}))
    source = reference_source(task)
    assert "run(group_list=groupList)" in source
    ast.parse(source)


def test_concurrent_operator_bindings_do_not_leak():
    async def run(name):
        token = current_project.set(Project(op_name=name, cases_total=3))
        try:
            await asyncio.sleep(.01)
            return current_project.get().host
        finally:
            current_project.reset(token)
    async def all_tasks():
        return await asyncio.gather(run("Add"), run("Mul"))
    assert asyncio.run(all_tasks()) == ["Add/kernel/op_host/Add.cpp", "Mul/kernel/op_host/Mul.cpp"]
    assert current_project.get().op_name == "Gelu"


def test_request_length_cap_is_not_mistaken_for_trajectory_exhaustion(monkeypatch):
    from examples.ascendc_operator.managed_project import trajectory_exhausted
    token = current_project.set(Project(op_name="Add", task_id="level1/Add"))
    monkeypatch.setenv("UNI_AGENT_CONTEXT_TOKENS", "262144")
    try:
        assert not trajectory_exhausted({"stop_reason": "max_tokens", "usage": {"input_tokens": 8000, "output_tokens": 8192}})
        assert trajectory_exhausted({"stop_reason": "max_tokens", "usage": {"input_tokens": 260000, "output_tokens": 2144}})
        assert trajectory_exhausted({"stop_reason": "max_tokens", "usage": {"input_tokens": 262144, "output_tokens": 0}})
    finally:
        current_project.reset(token)


def test_candidate_cannot_replace_reference_or_build_harness(tmp_path, monkeypatch):
    import sys
    platform = Path(__file__).parents[3] / "examples/ascendc_operator/platform"
    monkeypatch.syspath_prepend(str(platform))
    from build_job import validate_candidate
    stage = tmp_path / "stage"
    project = Project(op_name="Add", cases_total=3, stage=stage)
    for name in (*project.editable, "Add/kernel/setup.py", "input/Add.py", "input/Add.json"):
        path = stage / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("trusted content")
    def archive(tamper=None):
        stream = io.BytesIO()
        files = {project.host: b"new host", project.device: b"new device", "Add/kernel/setup.py": b"trusted content",
                 "__polar_reference/model.py": b"trusted content", "__polar_reference/cases.json": b"trusted content"}
        if tamper:
            files[tamper] = b"malicious replacement"
        with tarfile.open(fileobj=stream, mode="w:gz") as output:
            for name, content in files.items():
                member = tarfile.TarInfo(name); member.size = len(content)
                output.addfile(member, io.BytesIO(content))
        return stream.getvalue()
    validate_candidate(archive(), project)
    for name in ("__polar_reference/model.py", "Add/kernel/setup.py", "../escape"):
        with pytest.raises(ValueError):
            validate_candidate(archive(name), project)


def prepared_task(tmp_path):
    task = make_task(tmp_path, name="Add", count=3)
    stage = tmp_path / "tasks" / task["task_sha256"] / "staging"
    project = Project("Add", 3, task["task_id"], task["task_sha256"], stage)
    files = {**{name: "Original implementation placeholder" for name in project.editable},
             "CLAUDE.md": "Original cannbot role", "input/Add.py": reference_source(task),
             "input/Add.json": json.dumps(list(case_sidecars(task))),
             ".claude/skills/tilelang2ascend-translator/SKILL.md": "Original translator instructions"}
    for name, text in files.items():
        path = stage / name; path.parent.mkdir(parents=True, exist_ok=True); path.write_text(text)
    (stage.parent / "task.json").write_text(json.dumps(task))
    entry = {"op_name": "Add", "task_sha256": task["task_sha256"], "stage": str(stage.relative_to(tmp_path)),
             "reference_files": {name: hashlib.sha256((stage / name).read_bytes()).hexdigest()
                                 for name in ("input/Add.py", "input/Add.json")}}
    (tmp_path / "dataset-manifest.json").write_text(json.dumps({"tasks": {task["task_id"]: entry}}))
    return task, project


def test_generic_episode_uses_task_abi_feedback_and_fresh_final(tmp_path, monkeypatch):
    from examples.ascendc_operator import managed_project as managed
    from uni_agent.tasks.base import TaskResult
    task, project = prepared_task(tmp_path)
    monkeypatch.setenv("UNI_AGENT_T2A_RUN", str(tmp_path))
    monkeypatch.setenv("UNI_AGENT_T2A_JUDGE_QUEUE", str(tmp_path / "queue"))
    monkeypatch.setenv("UNI_AGENT_T2A_CONTEXT_LOADING", "tools")
    monkeypatch.setenv("UNI_AGENT_MAX_TURNS", "5")
    actions = iter([("Skill", {"skill": "tilelang2ascend-translator"}),
                    ("SubmitProject", {"host": "generated Add host implementation", "device": "generated Add device implementation"}),
                    ("Edit", {"file_path": project.device, "old_string": "generated", "new_string": "repaired"}),
                    ("CheckProject", {})])
    feedback = []
    class Client:
        def __init__(self, **kwargs): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *args): pass
        async def post(self, url, json):
            assert "Add/kernel/ops.h" in json["messages"][0]["content"]
            assert "Gelu" not in json["messages"][0]["content"]
            content = json["messages"][-1]["content"]
            if isinstance(content, list): feedback.extend(item["content"] for item in content)
            name, args = next(actions)
            return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {
                "content": [{"type": "tool_use", "id": name, "name": name, "input": args}],
                "stop_reason": "max_tokens", "usage": {"input_tokens": 10000, "output_tokens": 8192}})
    monkeypatch.setattr(managed.httpx, "AsyncClient", Client)
    checks = []
    async def judge(queue, candidate, seed, phase):
        assert current_project.get() == project and seed == 42
        with tarfile.open(candidate) as archive:
            text = archive.extractfile(project.device).read().decode()
            assert archive.extractfile("__polar_reference/model.py").read() == (project.stage / "input/Add.py").read_bytes()
        passed = 3 if text.startswith("repaired") else 1
        checks.append((phase, passed))
        context = {"candidate_sha256": "a"*64, "cases_passed": passed, "cases_total": 3,
                   "speedup_vs_torch": 1.2 if passed == 3 else None,
                   "error_type": None if passed == 3 else "correctness_failed"}
        return TaskResult(reward=.95 if passed == 3 else .04, accuracy=passed == 3, finished=True, extra_info=context), {
            "job_id": str(len(checks)), "metrics": {"ast_check_ok": True},
            "polar_skill_feedback": {"skills": ["ascendc-precision-debug"], "guidance": "repair from native evidence"}}
    monkeypatch.setattr(managed, "judge", judge)
    result = asyncio.run(managed.run_episode(session=SimpleNamespace(session_id="generic", base_url="http://gateway"),
        raw_prompt=[{"role": "user", "content": "Implement Add"}], model_name="fixture",
        tools_kwargs={"task": {"metadata": {**project.metadata, "workload_seed": 42}}}))
    assert checks == [("candidate", 1), ("candidate", 3), ("final", 3)]
    assert result.extra_info["task_sha256"] == task["task_sha256"]
    assert result.extra_info["cases_total"] == 3 and result.extra_info["compile_ok"] is True
    assert not result.extra_info["truncated"] and result.extra_info["stop_reason"] == "performance_target"
    assert any("ascendc-precision-debug" in value for value in feedback)
    assert current_project.get().op_name == "Gelu"


def test_native_acceptance_requires_matching_candidate_and_device_report(tmp_path):
    from examples.ascendc_operator import acceptance
    from polar.trajectory.evaluator.operator_reward import candidate_reward_from_metrics
    _, project = prepared_task(tmp_path)
    receipt = acceptance.submit(tmp_path, "Add", project.stage, 42, "plumbing_fixture")
    queue = tmp_path / "managed-queue" / receipt["request_id"]
    metrics = {"evaluated_candidate_sha256": receipt["candidate_sha256"], "ast_check_ok": True,
               "correctness_ok": False, "cases_passed": 1, "cases_total": 3, "error_type": "correctness_failed"}
    record = {**receipt, "job_id": "native-test-fixture", "metrics": metrics, "infrastructure_failure": False,
              "case_oks": [True, False, False], "ladder_reward": candidate_reward_from_metrics(metrics, "correctness_banded")}
    (queue / "result.json").write_text(json.dumps(record))
    report = acceptance.collect(tmp_path, [receipt])
    assert report["qualified_task_sha256"] == [project.task_sha256]
    assert report["results"][0]["source_kind"] == "plumbing_fixture"
    record.pop("case_oks")
    (queue / "result.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="device"):
        acceptance.collect(tmp_path, [receipt])
    record["infrastructure_failure"] = True
    (queue / "result.json").write_text(json.dumps(record))
    with pytest.raises(RuntimeError):
        acceptance.collect(tmp_path, [receipt])
