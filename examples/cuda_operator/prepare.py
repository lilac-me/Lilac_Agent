"""Create CUDA workspaces; reference code is inspected, never executed by the driver."""
from __future__ import annotations

import ast
from pathlib import Path
import shutil
from uni_agent.ascendc.devices import cuda_judge_device

BACKEND = "cuda_cpp"
HERE = Path(__file__).resolve().parent
SKILLS = ("cuda-kernel-generation", "cuda-debugging", "cuda-performance")


def validate_reference(source):
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            modules = [x.name for x in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            if any(x.split(".")[0] in {"torch_npu", "triton", "tilelang"} for x in modules):
                raise ValueError("CUDA references must use portable PyTorch; port the device-specific reference explicitly")
        if isinstance(node, ast.Attribute) and (node.attr == "npu" or node.attr.startswith("npu_")):
            raise ValueError("NPU-specific reference operation needs an explicit CUDA port")


def stage_workspace(stage, op, *, judge_device=None):
    judge_device = cuda_judge_device(judge_device)
    project = stage / op
    project.mkdir()
    (project / "binding.cpp").write_text('''#include <torch/extension.h>
torch::Tensor forward_cuda(torch::Tensor input);
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &forward_cuda);
}
''')
    (project / "kernel.cu").write_text('''#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
torch::Tensor forward_cuda(torch::Tensor input) {
    TORCH_CHECK(false, "Implement the CUDA kernel and adapt both source signatures to the task inputs");
}
''')
    for name in SKILLS:
        shutil.copytree(HERE / "skills" / name, stage / ".claude/skills" / name)
    (stage / ".claude/workflows").mkdir()
    (stage / "tools").mkdir()
    # Agent Bash is a protocol alias intercepted by the runner, never an arbitrary shell.
    (stage / "tools/cuda_eval_pipeline.sh").write_text(
        '#!/usr/bin/env bash\necho "Use CheckProject: this command is routed to an isolated CUDA judge." >&2\nexit 64\n')
    (stage / "CLAUDE.md").write_text(f'''# CUDA C++ operator generation on {judge_device}
Read input/{op}.py and input/{op}.json for the exact input order, workloads and tolerance.
Invoke Skill cuda-kernel-generation before implementing the extension.
Edit {op}/binding.cpp and {op}/kernel.cu. The compiled extension must expose forward(*inputs).
Adapt both C++ signatures for all tensors, scalar attributes, optional inputs and tensor lists in the task.
Return a Tensor or tuple/list of Tensors matching the reference. Implement computation in CUDA kernels.
Use the current PyTorch CUDA stream and device guard. Validate dtype, layout, shape and launch errors.
Do not call the PyTorch reference, use ATen arithmetic as the solution, copy answers, access judge files,
perform file/network/process I/O, or alter the test inputs. The judge owns compilation and evaluation.
CheckProject sends both files to an isolated GPU platform job; compilation never occurs in the NPU trainer.
Read polar_skill_feedback.guidance and invoke the requested skills before revising the implementation.
Keep correcting failed workloads, then optimize latency. The best candidate receives a fresh final judgment.
The source checker catches common violations; platform isolation remains necessary for native code.
''')
