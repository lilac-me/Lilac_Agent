"""Native CUDA C++ judge. Run ONLY inside an isolated, disposable platform GPU job.

The source screen is a task-integrity check, not a security sandbox. Platform pods
must isolate credentials, training storage and network from generated native code.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import tarfile
import time


class InfrastructureError(RuntimeError):
    pass


def validate_sources(binding, kernel):
    """Reject common non-kernel shortcuts; this does not prove native code safe."""
    if "PYBIND11_MODULE" not in binding or '"forward"' not in binding:
        raise ValueError("binding.cpp must export forward with PYBIND11_MODULE(TORCH_EXTENSION_NAME, ...)")
    if "__global__" not in kernel or "<<<" not in kernel:
        raise ValueError("kernel.cu must implement and launch a CUDA kernel")
    source = binding + "\n" + kernel
    forbidden = (r"\b(?:system|popen|fork|exec\w*|fopen|fstream|ifstream|ofstream|socket|dlsym|dlopen)\s*\(",
                 r"\b(?:PyRun\w*|PyImport\w*|eval|exec)\s*\(", r"\b(?:py|pybind11)::module",
                 r"(?:__polar_reference|judge_out|qualification\.json|metrics\.json)",
                 r"\.(?:cpu|numpy)\s*\(", r"\b(?:at|torch)::(?:gelu|add|mul|matmul|mm|bmm|relu|sigmoid|sum|mean|softmax)\s*\(")
    if any(re.search(pattern, source) for pattern in forbidden):
        raise ValueError("Source uses forbidden host computation, evaluator access or process/file I/O")


def unpack(path, root, op):
    allowed = {f"{op}/binding.cpp", f"{op}/kernel.cu", "__polar_reference/model.py", "__polar_reference/cases.json"}
    contents = {}
    with tarfile.open(path) as archive:
        for member in archive:
            if not member.isfile() or member.name not in allowed or member.name in contents or member.size > 1000000:
                raise ValueError("Unexpected candidate archive member")
            contents[member.name] = archive.extractfile(member).read()
    if set(contents) != allowed:
        raise ValueError("Incomplete CUDA project/reference archive")
    for name, data in contents.items():
        target = root / name
        if target.exists():
            raise ValueError("CUDA judge requires a fresh workspace")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)


def verify_device(expected):
    import torch
    from torch.utils.cpp_extension import CUDA_HOME
    from uni_agent.ascendc.devices import CUDA_JUDGE_DEVICES
    if expected not in CUDA_JUDGE_DEVICES or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise InfrastructureError("Expected exactly one isolated, explicitly bound L20 or H20")
    actual = torch.cuda.get_device_name(0)
    if actual != expected:
        raise InfrastructureError(f"Expected {expected}, platform assigned {actual}")
    if not CUDA_HOME or not (Path(CUDA_HOME) / "bin/nvcc").is_file() or not shutil.which("ninja") or not shutil.which("c++"):
        raise InfrastructureError("CUDA judge requires matching nvcc, ninja and a C++ compiler")
    try:
        assert (torch.ones(1, device="cuda") + 1).item() == 2
        torch.cuda.synchronize()
    except Exception as error:
        raise InfrastructureError("GPU runtime probe failed") from error
    # Images reused from H20 may export 9.0. Compile for the verified device,
    # not that inherited image setting (L20 requires sm_89).
    major, minor = torch.cuda.get_device_capability(0)
    os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
    return actual


def clone_tree(value, *, cuda=False):
    import torch
    if isinstance(value, torch.Tensor):
        return value.to("cuda" if cuda else value.device).clone(memory_format=torch.preserve_format)
    if isinstance(value, (list, tuple)):
        return type(value)(clone_tree(x, cuda=cuda) for x in value)
    if isinstance(value, dict):
        return {key: clone_tree(x, cuda=cuda) for key, x in value.items()}
    return value


def unchanged(before, after):
    import torch
    if isinstance(before, torch.Tensor):
        return isinstance(after, torch.Tensor) and before.shape == after.shape and before.dtype == after.dtype and torch.equal(before, after)
    if isinstance(before, (tuple, list)):
        return type(before) is type(after) and len(before) == len(after) and all(unchanged(x, y) for x, y in zip(before, after))
    return before == after


def compare_outputs(actual, expected, tolerance):
    import torch
    from npu_kernelbench.evaluator.correctness import compute_error_stats
    from npu_kernelbench.data.workload import ToleranceSpec
    if isinstance(expected, (tuple, list)):
        if not isinstance(actual, (tuple, list)) or len(actual) != len(expected):
            return False
        return all(compare_outputs(x, y, tolerance) for x, y in zip(actual, expected))
    if not isinstance(expected, torch.Tensor):
        raise InfrastructureError("CUDA v1 references must return tensors or tensor sequences")
    if expected.is_complex():
        raise InfrastructureError("Complex output tolerance requires a dedicated adapter")
    if (not isinstance(actual, torch.Tensor) or actual.shape != expected.shape or actual.dtype != expected.dtype
            or actual.device != expected.device):
        return False
    if not expected.is_floating_point():
        return torch.equal(actual, expected)
    _, failed = compute_error_stats(actual, expected, ToleranceSpec.model_validate(tolerance))
    return not failed


def latency_us(function, inputs, *, warmup=5, repeats=20, expected=None, tolerance=None):
    import torch
    def validate(output, fresh):
        if expected is not None and (not compare_outputs(output, expected, tolerance) or not unchanged(inputs, fresh)):
            raise ValueError("Candidate changed its output or mutated inputs during benchmarking")
    for _ in range(warmup):
        fresh = clone_tree(inputs)
        output = function(*fresh)
        torch.cuda.synchronize()
        validate(output, fresh)
        del output
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        fresh = clone_tree(inputs)
        torch.cuda.synchronize()
        start = time.perf_counter()
        output = function(*fresh)
        torch.cuda.synchronize()  # Includes work launched on auxiliary streams as well.
        samples.append((time.perf_counter() - start) * 1e6)
        validate(output, fresh)  # Outside the timed region; benchmark-only wrong answers are rejected.
        del output
    return statistics.median(samples)


def execute_candidate(root, op):
    """Child process: load trusted task, compile candidate, verify twice, then benchmark."""
    import torch
    from torch.utils.cpp_extension import load
    spec = importlib.util.spec_from_file_location("frozen_reference", root / "__polar_reference/model.py")
    reference = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(reference)
        groups = reference.get_input_groups()
        cases = [json.loads(line) for line in (root / "__polar_reference/cases.json").read_text().splitlines() if line.strip()]
        if not groups or len(groups) != len(cases):
            raise ValueError("Input group count differs from frozen workload count")
        model = reference.Model().eval().cuda()
    except Exception as error:
        raise InfrastructureError("Reference/input loading failed: " + str(error)[:1200]) from error
    build = root / "build"
    build.mkdir()
    try:
        candidate = load(name="lilac_" + os.environ["POLAR_CANDIDATE_SHA256"][:16],
                         sources=[str(root / op / "binding.cpp"), str(root / op / "kernel.cu")],
                         build_directory=str(build), extra_cflags=["-O3"], extra_cuda_cflags=["-O3"],
                         with_cuda=True, verbose=True)
    except Exception as error:
        return {"error_type": "compile_failed", "diagnostics": str(error)[-6000:]}
    case_oks, timings, comparisons = [], [], []
    with torch.inference_mode():
        for index, (cpu_inputs, case) in enumerate(zip(groups, cases)):
            try:
                inputs = clone_tree(cpu_inputs, cuda=True)
                golden = model(*clone_tree(inputs))
                torch.cuda.synchronize()
            except Exception as error:
                raise InfrastructureError(f"Reference/workload {index} failed: {str(error)[:1200]}") from error
            ok = True
            for _ in range(2):
                fresh = clone_tree(inputs)
                try:
                    actual = candidate.forward(*fresh)
                    torch.cuda.synchronize()
                except Exception as error:
                    return {"error_type": "cuda_run_crashed", "diagnostics": str(error)[:6000]}
                ok = compare_outputs(actual, golden, case["tolerance"]) and unchanged(inputs, fresh) and ok
                del actual
            case_oks.append(bool(ok))
            comparisons.append(f"case {index} ({case['uuid']}): {'pass' if ok else 'failed: output or input mutation'}")
            if ok:
                try:
                    ref_us = latency_us(model, inputs)
                except Exception as error:
                    raise InfrastructureError("Reference benchmark failed: " + str(error)[:1200]) from error
                try:
                    kernel_us = latency_us(candidate.forward, inputs, expected=golden, tolerance=case["tolerance"])
                except Exception as error:
                    return {"error_type": "cuda_run_crashed", "diagnostics": str(error)[:6000]}
                if not all(math.isfinite(x) and x > 0 for x in (ref_us, kernel_us)):
                    raise InfrastructureError("Invalid benchmark timings")
                timings.append({"case": index, "uuid": case["uuid"], "ref_us": ref_us,
                                "kernel_us": kernel_us, "speedup": ref_us / kernel_us})
            del inputs, golden
    return {"error_type": "" if all(case_oks) else "correctness_failed", "case_oks": case_oks,
            "per_case": timings, "comparisons": comparisons}


def score_result(result, sha, device):
    from operator_reward import candidate_reward_from_metrics, is_infra_failure
    cases = result.get("case_oks")
    correct = bool(cases) and all(cases)
    metrics = {"operator_backend": "cuda_cpp", "device_name": device,
               "evaluated_candidate_sha256": sha, "ast_check_ok": result.get("source_check_ok", True),
               "correctness_ok": correct, "success": correct, "error_type": result["error_type"]}
    if cases is not None:
        metrics.update(cases_passed=sum(cases), cases_total=len(cases))
    if correct:
        timings = result["per_case"]
        if len(timings) != len(cases) or any(not math.isfinite(x["speedup"]) or x["speedup"] <= 0 for x in timings):
            raise InfrastructureError("Incomplete performance evidence")
        metrics["perf_data"] = {"speedup_vs_torch": math.exp(statistics.mean(math.log(x["speedup"]) for x in timings)),
                                "aggregation": "geometric_mean_per_workload", "timing": "synchronized_wall_clock_median"}
    return metrics, candidate_reward_from_metrics(metrics, "correctness_banded"), is_infra_failure(metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--op", required=True)
    parser.add_argument("--child", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", args.op):
        parser.error("Invalid operator name")
    root = Path.cwd()
    if args.child:
        try:
            result = execute_candidate(root, args.op)
        except InfrastructureError as error:
            result = {"error_type": "input_load_failed", "diagnostics": str(error)}
        (root / "child-result.json").write_text(json.dumps(result))
        return
    sha = os.environ["POLAR_CANDIDATE_SHA256"]
    source = root / (args.op + "_impl.tar.gz")
    if hashlib.sha256(source.read_bytes()).hexdigest() != sha:
        raise ValueError("Candidate digest differs from controller request")
    device = ""
    try:
        device = verify_device(os.environ["POLAR_EXPECTED_DEVICE"])
    except InfrastructureError as error:
        result = {"error_type": "judge_container_failed", "diagnostics": str(error)}
    else:
        unpack(source, root, args.op)
        try:
            validate_sources((root / args.op / "binding.cpp").read_text(), (root / args.op / "kernel.cu").read_text())
        except ValueError as error:
            result = {"source_check_ok": False, "error_type": "source_check_failed", "diagnostics": str(error)}
        else:
            with (root / "native.log").open("w") as log:
                try:
                    child = subprocess.run([sys.executable, "-m", "examples.cuda_operator.judge", "--op", args.op, "--child"],
                                           stdout=log, stderr=subprocess.STDOUT, timeout=1200)
                    path = root / "child-result.json"
                    result = (json.loads(path.read_text()) if child.returncode == 0 and path.is_file() else
                              {"error_type": "judge_classification_failed", "diagnostics": "Candidate process ended without a complete verdict"})
                except subprocess.TimeoutExpired:
                    result = {"error_type": "judge_classification_failed", "diagnostics": "Compile/evaluate timeout; no numerical verdict inferred"}
    metrics, reward, infra = score_result(result, sha, device)
    out = root / "judge_out"
    out.mkdir(exist_ok=True)
    diagnostics = result.get("diagnostics", "")
    if (root / "native.log").is_file():
        diagnostics += "\n" + (root / "native.log").read_text(errors="replace")[-12000:]
    (out / "metrics_error.log").write_text(diagnostics)
    (out / "metrics.json").write_text(json.dumps(metrics))
    (out / "verify_report.json").write_text(json.dumps({k: result[k] for k in ("case_oks", "comparisons") if k in result}))
    (out / "performance.json").write_text(json.dumps({"per_case": result.get("per_case", [])}))
    record = {"candidate_sha256": sha, "seed": int(os.environ["UNI_AGENT_WORKLOAD_SEED"]),
              "task_sha256": os.environ["UNI_AGENT_TASK_SHA256"], "metrics": metrics,
              "ladder_reward": reward, "infrastructure_failure": infra}
    (out / "qualification.json").write_text(json.dumps(record))
    print("POLAR_QUALIFICATION_READY", flush=True)


if __name__ == "__main__":
    main()
