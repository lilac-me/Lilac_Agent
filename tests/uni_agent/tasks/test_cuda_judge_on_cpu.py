"""CPU contracts for heterogeneous NPU training / CUDA judging. No GPU results are fabricated."""
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tarfile

import pytest

from examples.ascendc_operator import acceptance, launch, managed_project, prepare_dataset
from examples.cuda_operator import judge, prepare, support
from uni_agent.ascendc.assets import reference_source
from uni_agent.ascendc.project import bind_project, current_project
from uni_agent.tasks.ascendc.managed import managed_judge_result
from tests.uni_agent.tasks.test_kernelgen_dataset_on_cpu import make_task

ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture
def cuda_run(tmp_path, monkeypatch):
    task = make_task(tmp_path, name="Gelu", count=3)
    monkeypatch.setattr(prepare_dataset, "discover", lambda _: [task])
    monkeypatch.setattr(prepare_dataset, "revision", lambda _: "pinned-test-revision")
    run = tmp_path / "run"
    prepare_dataset.prepare(tmp_path, tmp_path, run, operators=["Gelu"], split_by="seed", backend="cuda_cpp")
    project = bind_project(run, {k: task[k] for k in ("task_id", "task_sha256", "op_name", "cases_total")})
    return run, task, project


def test_cuda_dataset_keeps_npu_training_identity_and_uses_separate_skills(cuda_run):
    import pyarrow.parquet as pq
    run, task, project = cuda_run
    assert project.editable == ("Gelu/binding.cpp", "Gelu/kernel.cu")
    assert project.judge_identity == {"operator_backend": "cuda_cpp", "judge_device": "NVIDIA L20"}
    assert "cuda_eval_pipeline.sh" in project.command
    row = pq.read_table(run / "train.parquet").to_pylist()[0]
    assert row["extra_info"]["tools_kwargs"]["task"]["metadata"]["operator_backend"] == "cuda_cpp"
    assert "CUDA C++" in row["prompt"][0]["content"]
    assert "AscendC" not in row["prompt"][0]["content"]
    skills = {x.parent.name for x in (project.stage / ".claude/skills").glob("*/SKILL.md")}
    assert skills == set(prepare.SKILLS)
    assert "import torch_npu" not in (project.stage / "input/Gelu.py").read_text()
    # Initial source is intentionally unfinished, never a passing solution fixture.
    assert "Implement the CUDA kernel" in (project.stage / project.device).read_text()
    with pytest.raises(ValueError, match="backend/device"):
        bind_project(run, {**project.metadata, "operator_backend": "ascendc"})
    before = project.stage / "input/Gelu.py"
    before.write_text(before.read_text() + "\n# tampered")
    with pytest.raises(ValueError, match="Immutable"):
        bind_project(run, project.metadata)


@pytest.mark.parametrize("source", ["import torch_npu\ndef run(x): return x", "import torch\ndef run(x): return x.npu()",
                                     "import torch\ndef run(x): return torch.ops.npu.npu_gelu(x)"])
def test_device_specific_references_are_not_silently_reinterpreted(source):
    with pytest.raises(ValueError, match="reference"):
        prepare.validate_reference(source)


def test_cuda_requires_explicit_subset_and_rejects_ascend_sdk(tmp_path):
    for kw in ({}, {"operators": ["Gelu"], "sdk_root": tmp_path}):
        with pytest.raises(ValueError, match="explicit operator"):
            prepare_dataset.prepare(tmp_path, tmp_path, tmp_path / "run", backend="cuda_cpp", **kw)


def test_h20_binding_reaches_dataset_skills_and_rejects_l20_results(tmp_path, monkeypatch, polar_reward):
    import pyarrow.parquet as pq
    task = make_task(tmp_path, name="Gelu", count=3)
    monkeypatch.setattr(prepare_dataset, "discover", lambda _: [task])
    monkeypatch.setattr(prepare_dataset, "revision", lambda _: "pinned-test-revision")
    run = tmp_path / "h20"
    prepare_dataset.prepare(tmp_path, tmp_path, run, operators=["Gelu"], split_by="seed",
                            backend="cuda_cpp", judge_device="NVIDIA H20")
    metadata = {k: task[k] for k in ("task_id", "task_sha256", "op_name", "cases_total")}
    project = bind_project(run, metadata)
    assert project.judge_device == "NVIDIA H20"
    assert "on NVIDIA H20" in (project.stage / "CLAUDE.md").read_text()
    row = pq.read_table(run / "train.parquet").to_pylist()[0]
    assert row["extra_info"]["tools_kwargs"]["task"]["metadata"]["judge_device"] == "NVIDIA H20"
    with pytest.raises(ValueError, match="backend/device"):
        bind_project(run, {**metadata, "judge_device": "NVIDIA L20"})
    metrics, reward, infra = judge.score_result(
        {"error_type": "", "case_oks": [True] * 3, "per_case": [{"speedup": 1.0}] * 3}, "a" * 64, "NVIDIA L20")
    record = dict(metrics=metrics, candidate_sha256="a" * 64, seed=42,
                  task_sha256=project.task_sha256, ladder_reward=reward, infrastructure_failure=infra)
    with pytest.raises(ValueError, match="device"):
        managed_judge_result(record, job_id="h20-test", candidate_sha256="a" * 64, seed=42,
                             expected_cases=3, task_sha256=project.task_sha256, **project.judge_identity)


@pytest.mark.parametrize("device", ["NVIDIA H20", "NVIDIA L20"])
def test_cuda_probe_checks_exact_actual_device_before_execution(device, monkeypatch, tmp_path):
    import torch
    import torch.utils.cpp_extension as cpp
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin/nvcc").touch()
    monkeypatch.setattr(cpp, "CUDA_HOME", str(tmp_path))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _: device)
    capability = (8, 9) if device == "NVIDIA L20" else (9, 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: capability)
    monkeypatch.setenv("TORCH_CUDA_ARCH_LIST", "9.0" if device == "NVIDIA L20" else "8.9")
    monkeypatch.setattr(judge.shutil, "which", lambda _: "/test/tool")
    class Probe:
        def __add__(self, value):
            return self
        def item(self):
            return 2
    monkeypatch.setattr(torch, "ones", lambda *a, **kw: Probe())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    assert judge.verify_device(device) == device
    assert judge.os.environ["TORCH_CUDA_ARCH_LIST"] == ".".join(map(str, capability))
    other = "NVIDIA L20" if device == "NVIDIA H20" else "NVIDIA H20"
    with pytest.raises(judge.InfrastructureError, match="platform assigned"):
        judge.verify_device(other)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
    with pytest.raises(judge.InfrastructureError, match="exactly one"):
        judge.verify_device(device)


def test_cuda_command_cannot_fall_back_to_ascend_or_arbitrary_shell(cuda_run):
    _, _, project = cuda_run
    token = current_project.set(project)
    try:
        assert managed_project.is_evaluator_command(project.command)
        assert not managed_project.is_evaluator_command(project.command.replace("cuda_eval", "ascendc_eval"))
        assert not managed_project.is_evaluator_command(project.command + "; rm -rf anything")
    finally:
        current_project.reset(token)


def test_cuda_native_archive_rejects_links_extra_files_and_escape(tmp_path):
    op = "Gelu"
    names = ["Gelu/binding.cpp", "Gelu/kernel.cu", "__polar_reference/model.py", "__polar_reference/cases.json"]
    for extra in ("../escape", "Gelu/setup.py", "link"):
        package = tmp_path / (extra.replace("/", "_") + ".tar.gz")
        with tarfile.open(package, "w:gz") as tar:
            for name in [*names, extra]:
                info = tarfile.TarInfo(name)
                if name == "link":
                    info.type = tarfile.SYMTYPE; info.linkname = "/etc/passwd"
                    tar.addfile(info)
                else:
                    info.size = 1; tar.addfile(info, io.BytesIO(b"x"))
        with pytest.raises(ValueError, match="Unexpected"):
            judge.unpack(package, tmp_path / "isolated", op)
        assert not (tmp_path / "isolated").exists()


def test_cuda_source_screen_rejects_obvious_shortcuts():
    fixture = ROOT / "examples/cuda_operator/fixtures/Gelu"
    binding = (fixture / "binding.cpp").read_text()
    kernel = (fixture / "kernel.cu").read_text()
    judge.validate_sources(binding, kernel)
    for shortcut in ('torch::gelu(input);', 'system("command");', 'fopen("path", "w");', 'x.cpu();'):
        with pytest.raises(ValueError, match="forbidden"):
            judge.validate_sources(binding, kernel + shortcut)
    with pytest.raises(ValueError, match="CUDA kernel"):
        judge.validate_sources(binding, "return input;")


@pytest.fixture
def polar_reward(monkeypatch):
    from polar.trajectory.evaluator import operator_reward
    monkeypatch.setitem(sys.modules, "operator_reward", operator_reward)
    return operator_reward


@pytest.mark.parametrize("state", ["compile", "partial", "correct", "infra"])
def test_cuda_metrics_preserve_polar_ladder_and_device_identity(state, polar_reward):
    native = {"error_type": "compile_failed"}
    if state in {"partial", "correct"}:
        native = {"error_type": "correctness_failed" if state == "partial" else "",
                  "case_oks": [True, state == "correct"],
                  "per_case": [{"speedup": 1.0}, {"speedup": 1.0}]}
    elif state == "infra":
        native = {"error_type": "input_load_failed"}
    sha, task = "a" * 64, "b" * 64
    metrics, reward, infra = judge.score_result(native, sha, "NVIDIA L20")
    assert reward == polar_reward.candidate_reward_from_metrics(metrics, "correctness_banded")
    if state == "infra":
        assert infra and reward is None
        return
    assert not infra
    record = {"metrics": metrics, "ladder_reward": reward, "infrastructure_failure": False,
              "candidate_sha256": sha, "task_sha256": task, "seed": 42}
    if "case_oks" in native:
        record["case_oks"] = native["case_oks"]
    args = dict(job_id="isolated-test", candidate_sha256=sha, seed=42, expected_cases=2,
                task_sha256=task, operator_backend="cuda_cpp", judge_device="NVIDIA L20")
    result = managed_judge_result(record, **args)
    assert result.reward == pytest.approx({"compile": 0, "partial": .065, "correct": .95}[state])
    assert result.extra_info["judge_device"] == "NVIDIA L20"
    with pytest.raises(ValueError, match="backend/device"):
        managed_judge_result(record, **{**args, "judge_device": "Ascend910B2"})


def test_npu_recipe_is_retained_for_cuda_tasks(tmp_path):
    config = json.loads((ROOT / "examples/cuda_operator/train.example.json").read_text())
    config["run_dir"] = str(tmp_path)
    (tmp_path / "dataset-manifest.json").write_text("{}")
    text = launch.render(config).read_text()
    assert "npu_ascendc" in text and "export USP_SIZE=4" in text
    assert "cross_entropy_loss_implementation=chunk_loss" in text
    assert "train_npu.sh" in text and "CUDA_VISIBLE_DEVICES" not in text
    assert config["judge"] == {"operator_backend": "cuda_cpp", "device": "NVIDIA L20"}


def test_wrong_judge_target_fails_before_model_or_resource_access(cuda_run):
    run, _, _ = cuda_run
    config = json.loads((ROOT / "examples/ascendc_operator/train.example.json").read_text())
    config["run_dir"] = str(run)
    with pytest.raises(ValueError, match="judge target"):
        launch.preflight(config)


def test_gpu_job_preserves_template_and_rejects_wrong_backend(cuda_run, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "examples/ascendc_operator/platform"))
    import build_job
    run, _, project = cuda_run
    package = tmp_path / project.archive
    token = current_project.set(project)
    try:
        managed_project.pack(project.stage, project.stage, package)
    finally:
        current_project.reset(token)
    archive = tmp_path / "support.tar.xz"; archive.write_bytes(b"test support")
    manifest = {"operator_backend": "cuda_cpp", "judge_device": "NVIDIA L20",
                "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest()}
    archive.with_suffix(".manifest.json").write_text(json.dumps(manifest))
    template = {"CustomJob": {"BuId": 47, "BlId": 3, "ResourceParam": {
        "Roles": [{"Resource": [{"Gpu": 1, "GpuType": "L20", "Cpu": 8, "Memory": 65536}]}]}, "JobParam": {}}}
    path = tmp_path / "template.json"; path.write_text(json.dumps(template))
    site = {"idc": "yg", "max_cards": 4, "bu_id": 47, "bl_id": 3, "operator_backend": "cuda_cpp",
            "expected_device": "NVIDIA L20", "job_template": str(path), "support_archive": str(archive)}
    monkeypatch.setattr(build_job, "settings", lambda: site)
    job = build_job.job("uni-polar-test", 42, 1, package, project)["CustomJob"]
    resource = job["ResourceParam"]["Roles"][0]["Resource"][0]
    assert resource == template["CustomJob"]["ResourceParam"]["Roles"][0]["Resource"][0]
    assert job["JobParam"]["Env"]["POLAR_EXPECTED_DEVICE"] == "NVIDIA L20"
    with pytest.raises(ValueError, match="one matching L20"):
        build_job.job("uni-polar-test", 42, 4, package, project)
    site["operator_backend"] = "ascendc"
    with pytest.raises(ValueError, match="backend"):
        build_job.job("uni-polar-test", 42, 1, package, project)


def test_cuda_acceptance_receipt_and_skill_routes(cuda_run, monkeypatch):
    run, _, project = cuda_run
    receipt = acceptance.submit(run, "Gelu", ROOT / "examples/cuda_operator/fixtures", 42, "plumbing_fixture")
    assert receipt["operator_backend"] == "cuda_cpp" and receipt["judge_device"] == "NVIDIA L20"
    monkeypatch.syspath_prepend(str(ROOT / "examples/ascendc_operator/platform"))
    import skill_feedback
    monkeypatch.setattr(skill_feedback, "settings", lambda: {"operator_backend": "cuda_cpp"})
    for correct, skill in ((False, "cuda-debugging"), (True, "cuda-performance")):
        route = skill_feedback.skill_feedback(run, {"metrics": {"correctness_ok": correct}})
        assert route["skills"] == [skill] and skill in route["guidance"]


def test_pinned_generator_patch_preserves_cpu_values_without_torch_npu(monkeypatch):
    import torch
    base = os.environ.get("ASCENDC_KERNELGEN_ROOT")
    if not base:
        pytest.skip("Set ASCENDC_KERNELGEN_ROOT for pinned generator parity")
    source = Path(base).parent / "npu-kernelbench/src/npu_kernelbench/evaluator/generator.py"
    monkeypatch.syspath_prepend(str(source.parents[2]))
    original, patched = {}, {}
    exec(compile(source.read_bytes(), str(source), "exec"), original)
    exec(compile(support.patch_generator(source.read_bytes()), str(source), "exec"), patched)
    from npu_kernelbench.data.definition import Definition
    from npu_kernelbench.data.workload import Workload
    definition_path = next(Path(base).glob("**/Gelu/definition.json"))
    definition = Definition.model_validate_json(definition_path.read_text())
    workload_path = next(definition_path.parent.glob("workload.jsonl"))
    case = Workload.model_validate_json(workload_path.read_text().splitlines()[0])
    # The original function assumes torch.npu exists; use only an unavailable-device seed stub.
    from types import SimpleNamespace
    monkeypatch.setattr(torch, "npu", SimpleNamespace(is_available=lambda: False, _is_in_bad_fork=lambda: False, manual_seed_all=lambda seed: None), raising=False)
    expected = original["gen_inputs"](definition, case, "cpu", seed=22000)
    monkeypatch.delattr(torch, "npu")
    actual = patched["gen_inputs"](definition, case, "cpu", seed=22000)
    assert judge.unchanged(expected, actual)
    with pytest.raises(ValueError, match="dataset revision"):
        support.patch_generator(source.read_bytes() + b"\n")


def test_packaged_cuda_runtime_cold_imports_without_any_npu_dependency(tmp_path):
    import subprocess
    base = os.environ.get("ASCENDC_KERNELGEN_ROOT")
    polar = os.environ.get("ASCENDC_POLAR_ROOT")
    if not base or not polar:
        pytest.skip("Set pinned dataset and Polar roots for runtime packaging")
    archive = tmp_path / "support.tar.xz"
    support.prepare(Path(polar), Path(base).parent, archive, judge_device="NVIDIA H20")
    with tarfile.open(archive) as package:
        package.extractall(tmp_path / "runtime", filter="data")
    runtime = tmp_path / "runtime"
    script = '''import importlib.abc, sys
class NoNPU(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "torch_npu" or fullname.startswith("torch_npu."):
            raise AssertionError("CUDA runtime imported an NPU backend")
sys.meta_path.insert(0, NoNPU())
import torch
from npu_kernelbench.evaluator.generator import gen_inputs
from npu_kernelbench.evaluator.correctness import compute_error_stats
from examples.cuda_operator.judge import compare_outputs
assert compare_outputs(torch.ones(2), torch.ones(2), {})
assert not any(x == "torch_npu" or x.startswith("torch_npu.") for x in sys.modules)
'''
    env = dict(os.environ, TORCH_DEVICE_BACKEND_AUTOLOAD="0",
               PYTHONPATH=f"{runtime}:{runtime}/npu-kernelbench/src")
    proc = subprocess.run([sys.executable, "-c", script], cwd=runtime, env=env,
                          capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    manifest = json.loads(archive.with_suffix(".manifest.json").read_text())
    assert manifest["judge_device"] == "NVIDIA H20"
    assert manifest["evaluator_init_original_sha256"] == support.EVALUATOR_INIT_SHA256
    with pytest.raises(ValueError, match="import adapter"):
        support.patch_evaluator_init(b"unreviewed exports")


def test_comparator_does_not_round_int64_or_accept_wrong_shapes(monkeypatch):
    import torch
    base = os.environ.get("ASCENDC_KERNELGEN_ROOT")
    if not base:
        pytest.skip("Set ASCENDC_KERNELGEN_ROOT for upstream tolerance comparison")
    monkeypatch.syspath_prepend(str(Path(base).parent / "npu-kernelbench/src"))
    reference = torch.tensor([2**55], dtype=torch.int64)
    assert not judge.compare_outputs(reference + 1, reference, {})
    assert not judge.compare_outputs(torch.zeros(2), torch.zeros(1), {})
    assert judge.compare_outputs(torch.ones(3), torch.ones(3), {})
    assert not judge.compare_outputs(torch.full((3,), float('nan')), torch.ones(3), {})


def test_cuda_agent_follows_feedback_revises_source_and_rejudges_best(cuda_run, monkeypatch):
    """Mocked transport contract only: no claim of compiling or executing CUDA on CPU."""
    import asyncio
    from types import SimpleNamespace
    from uni_agent.tasks.base import TaskResult
    run, task, project = cuda_run
    monkeypatch.setenv("UNI_AGENT_T2A_RUN", str(run))
    monkeypatch.setenv("UNI_AGENT_T2A_JUDGE_QUEUE", str(run / "managed-queue"))
    monkeypatch.setenv("UNI_AGENT_T2A_CONTEXT_LOADING", "tools")
    monkeypatch.setenv("UNI_AGENT_T2A_INFERENCE_PROFILE", "vime")
    actions = iter([
        ("Skill", {"skill": "cuda-kernel-generation"}),
        ("Write", {"file_path": project.host, "content": "generated test binding source"}),
        ("Write", {"file_path": project.device, "content": "generated test CUDA source"}),
        ("Skill", {"skill": "cuda-debugging", "args": "repair the failed workload"}),
        ("Edit", {"file_path": project.device, "old_string": "generated", "new_string": "repaired"}),
        ("CheckProject", {}),
    ])
    requests, checks = [], []
    class Client:
        def __init__(self, **kwargs): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *args): pass
        async def post(self, url, json):
            requests.append(json)
            name, args = next(actions)
            return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {
                "content": [{"type": "tool_use", "id": str(len(requests)), "name": name, "input": args}],
                "stop_reason": "tool_use", "usage": {"input_tokens": 10000, "output_tokens": 400}})
    async def mock_judge(queue, candidate, seed, phase):
        assert current_project.get().backend == "cuda_cpp"
        with tarfile.open(candidate) as archive:
            text = archive.extractfile(project.device).read().decode()
        passed = 3 if text.startswith("repaired") else 1
        checks.append((phase, passed))
        context = {"candidate_sha256": hashlib.sha256(candidate.read_bytes()).hexdigest(),
                   "cases_passed": passed, "cases_total": 3,
                   "speedup_vs_torch": 1.2 if passed == 3 else None,
                   "error_type": None if passed == 3 else "correctness_failed"}
        return TaskResult(reward=.96 if passed == 3 else .05, accuracy=passed == 3, finished=True, extra_info=context), {
            "job_id": "mock-contract-" + str(len(checks)), "metrics": {"ast_check_ok": True},
            "polar_skill_feedback": {"skills": ["cuda-debugging"], "guidance": "repair from CUDA evidence"}}
    monkeypatch.setattr(managed_project.httpx, "AsyncClient", Client)
    monkeypatch.setattr(managed_project, "judge", mock_judge)
    result = asyncio.run(managed_project.run_episode(
        session=SimpleNamespace(session_id="cuda-contract", base_url="http://gateway"),
        raw_prompt=[{"role": "user", "content": "Implement CUDA GELU"}], model_name="fixture",
        tools_kwargs={"task": {"metadata": {**project.metadata, "workload_seed": 42}}}))
    assert checks == [("candidate", 1), ("candidate", 3), ("final", 3)]
    assert result.extra_info["operator_backend"] == "cuda_cpp"
    assert result.extra_info["judge_device"] == "NVIDIA L20"
    assert "cuda-debugging" in result.extra_info["skill_reads"]
    assert result.finished and not result.extra_info["truncated"]
    assert "cuda-kernel-generation" in requests[0]["messages"][0]["content"]
    assert "tilelang2ascend" not in requests[0]["system"]


def test_benchmark_rechecks_candidate_outputs_after_timed_calls(monkeypatch):
    import torch
    base = os.environ.get("ASCENDC_KERNELGEN_ROOT")
    if not base:
        pytest.skip("Set ASCENDC_KERNELGEN_ROOT for upstream tolerance comparison")
    monkeypatch.syspath_prepend(str(Path(base).parent / "npu-kernelbench/src"))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    calls = []
    def stateful(value):
        calls.append(1)
        return value + (1 if len(calls) == 1 else 2)
    with pytest.raises(ValueError, match="during benchmarking"):
        judge.latency_us(stateful, [torch.zeros(3)], warmup=0, repeats=2, expected=torch.ones(3), tolerance={})
    assert len(calls) == 2
