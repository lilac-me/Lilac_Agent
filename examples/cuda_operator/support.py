"""Package the CUDA judge and a narrowly patched, pinned CPU input generator."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile

GENERATOR_SHA256 = "7e921faa284024e23dfa0f4c34315f6cd5d3301baf78827af4cf04a8cec5bb8c"
EVALUATOR_INIT_SHA256 = "e7e27e118a744d5ebb089a72e361e489119b9e15a19f0f1b5522aba54dffe47a"
HERE = Path(__file__).resolve().parent


def patch_generator(source):
    if hashlib.sha256(source).hexdigest() != GENERATOR_SHA256:
        raise ValueError("Review the CUDA generator adapter for this dataset revision")
    old = b"if torch.npu.is_available():"
    assert source.count(old) == 1
    return source.replace(old, b'if hasattr(torch, "npu") and torch.npu.is_available():')


def patch_evaluator_init(source):
    if hashlib.sha256(source).hexdigest() != EVALUATOR_INIT_SHA256:
        raise ValueError("Review the CUDA evaluator import adapter for this dataset revision")
    # CUDA imports generator/correctness directly. The upstream convenience exports
    # eagerly import its NPU builder/profiler, which do not belong in this runtime.
    return b'"""CUDA runtime: import generator and correctness by their module paths."""\n'


def prepare(polar, dataset, output, *, judge_device=None):
    from uni_agent.ascendc.devices import cuda_judge_device
    judge_device = cuda_judge_device(judge_device)
    lock = json.loads((HERE.parents[1] / "upstream.lock.json").read_text())
    revisions = {}
    for name, root in (("polar", polar), ("kernelgen", dataset)):
        revision = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
        if revision != lock[name]["commit"]:
            raise ValueError("CUDA judge requires locked " + name + " revision")
        revisions[name + "_commit"] = revision
    files = {}
    package = dataset / "npu-kernelbench/src/npu_kernelbench"
    for path in package.rglob("*.py"):
        if not path.is_symlink() and "__pycache__" not in path.parts:
            files["npu-kernelbench/src/npu_kernelbench/" + path.relative_to(package).as_posix()] = path.read_bytes()
    generator = "npu-kernelbench/src/npu_kernelbench/evaluator/generator.py"
    files[generator] = patch_generator(files[generator])
    evaluator_init = "npu-kernelbench/src/npu_kernelbench/evaluator/__init__.py"
    files[evaluator_init] = patch_evaluator_init(files[evaluator_init])
    for name in ("__init__.py", "judge.py"):
        files["examples/cuda_operator/" + name] = (HERE / name).read_bytes()
    files["examples/__init__.py"] = b""
    files["uni_agent/__init__.py"] = b""
    files["uni_agent/ascendc/__init__.py"] = b""
    files["uni_agent/ascendc/devices.py"] = (HERE.parents[1] / "uni_agent/ascendc/devices.py").read_bytes()
    files["qualification.sh"] = (HERE / "qualification.sh").read_bytes()
    files["operator_reward.py"] = (polar / "src/polar/trajectory/evaluator/operator_reward.py").read_bytes()
    for name, root in (("polar", polar), ("kernelgen", dataset)):
        for license_path in root.glob("LICENSE*"):
            if license_path.is_file():
                files[f"licenses/{name}/" + license_path.name] = license_path.read_bytes()
    with output.open("xb") as stream, tarfile.open(fileobj=stream, mode="w:xz") as archive:
        for name, raw in sorted(files.items()):
            member = tarfile.TarInfo(name)
            member.size = len(raw)
            member.mode = 0o644
            archive.addfile(member, io.BytesIO(raw))
    provenance = {**revisions, "operator_backend": "cuda_cpp", "judge_device": judge_device,
                  "generator_original_sha256": GENERATOR_SHA256,
                  "generator_change": "Guard the optional torch.npu seed hook; CPU random generation remains identical",
                  "evaluator_init_original_sha256": EVALUATOR_INIT_SHA256,
                  "evaluator_init_change": "Remove eager NPU evaluator exports; use unchanged generator/correctness module APIs",
                  "files": {name: hashlib.sha256(raw).hexdigest() for name, raw in files.items()},
                  "archive_sha256": hashlib.sha256(output.read_bytes()).hexdigest()}
    output.with_suffix(".manifest.json").write_text(json.dumps(provenance, indent=2))
    print(json.dumps({"runtime_files": len(files), "operator_backend": "cuda_cpp", "archive_sha256": provenance["archive_sha256"]}))
