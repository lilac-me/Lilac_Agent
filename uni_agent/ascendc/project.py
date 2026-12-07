"""Per-episode immutable task binding; ContextVar keeps concurrent operators separate."""
from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

from .dataset import SAFE_NAME, verify_task
from .devices import CUDA_JUDGE_DEVICES


@dataclass(frozen=True)
class Project:
    op_name: str = "Gelu"
    cases_total: int = 7
    task_id: str | None = None
    task_sha256: str | None = None
    stage: Path | None = None
    backend: str = "ascendc"
    judge_device: str | None = None

    def __post_init__(self):
        if self.backend not in {"ascendc", "cuda_cpp"}:
            raise ValueError("Unknown operator backend")
        if self.backend == "cuda_cpp" and self.judge_device not in CUDA_JUDGE_DEVICES:
            raise ValueError("CUDA requires an explicitly bound NVIDIA L20 or NVIDIA H20 judge")

    @property
    def host(self):
        if self.backend == "cuda_cpp":
            return f"{self.op_name}/binding.cpp"
        return f"{self.op_name}/kernel/op_host/{self.op_name}.cpp"

    @property
    def device(self):
        if self.backend == "cuda_cpp":
            return f"{self.op_name}/kernel.cu"
        return f"{self.op_name}/kernel/op_kernel/{self.op_name}_kernel.cpp"

    @property
    def editable(self):
        core = (self.host, self.device)
        return (core + (f"{self.op_name}/kernel/ops.h", f"{self.op_name}/kernel/register.cpp",
                        f"{self.op_name}/model_new_ascendc.py")) if self.task_id and self.backend == "ascendc" else core

    @property
    def evaluator(self):
        return "tools/cuda_eval_pipeline.sh" if self.backend == "cuda_cpp" else "tools/ascendc_eval_pipeline.sh"

    @property
    def translator(self):
        return "cuda-kernel-generation" if self.backend == "cuda_cpp" else "tilelang2ascend-translator"

    @property
    def profiling_skill(self):
        return "cuda-performance" if self.backend == "cuda_cpp" else "ops-profiling"

    @property
    def judge_identity(self):
        return {"operator_backend": self.backend, "judge_device": self.judge_device} if self.backend == "cuda_cpp" else {}

    @property
    def archive(self):
        return self.op_name + "_impl.tar.gz"

    @property
    def command(self):
        return (f"bash /opt/workspace/agent_workdir/{self.evaluator} --op_name "
                f"{self.op_name} --impl output/submission/{self.archive} --out_dir judge_out")

    @property
    def metadata(self):
        return ({"task_id": self.task_id, "task_sha256": self.task_sha256,
                 "op_name": self.op_name, "cases_total": self.cases_total, **self.judge_identity} if self.task_id else {})


current_project = ContextVar("ascendc_project", default=Project())


def bind_project(run, metadata):
    if "task_id" not in metadata:
        if metadata.get("op_name", "Gelu") != "Gelu":
            raise ValueError("Non-GELU tasks require a verified task manifest")
        return Project(stage=run / "staging")
    manifest = json.loads((run / "dataset-manifest.json").read_text())
    backend = manifest.get("operator_backend", "ascendc")
    device = manifest.get("judge_device")
    if metadata.get("operator_backend", backend) != backend or metadata.get("judge_device", device) != device:
        raise ValueError("Request backend/device differs from the frozen dataset manifest")
    entry = manifest["tasks"][metadata["task_id"]]
    stage = (run / entry["stage"]).resolve()
    if not stage.is_relative_to(run.resolve()):
        raise ValueError("Task workspace escapes the prepared run")
    task = verify_task(json.loads((stage.parent / "task.json").read_text()))
    for key in ("op_name", "task_id", "task_sha256", "cases_total"):
        if metadata.get(key) != task[key]:
            raise ValueError(f"Task metadata differs from the prepared catalog: {key}")
    if not SAFE_NAME.fullmatch(task["op_name"]) or entry["task_sha256"] != task["task_sha256"]:
        raise ValueError("Task identity mismatch")
    for name, expected in entry["reference_files"].items():
        source = (stage / name).resolve()
        if not source.is_relative_to(stage) or hashlib.sha256(source.read_bytes()).hexdigest() != expected:
            raise ValueError("Immutable task reference was modified")
    return Project(task["op_name"], task["cases_total"], task["task_id"], task["task_sha256"], stage, backend, device)
