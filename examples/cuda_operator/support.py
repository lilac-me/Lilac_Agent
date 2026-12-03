"""Package the CUDA judge and a narrowly patched, pinned CPU input generator."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile

GENERATOR_SHA256 = "7e921faa284024e23dfa0f4c34315f6cd5d3301baf78827af4cf04a8cec5bb8c"
HERE = Path(__file__).resolve().parent


def patch_generator(source):
    if hashlib.sha256(source).hexdigest() != GENERATOR_SHA256:
        raise ValueError("Review the CUDA generator adapter for this dataset revision")
    old = b"if torch.npu.is_available():"
    assert source.count(old) == 1
    return source.replace(old, b'if hasattr(torch, "npu") and torch.npu.is_available():')


def prepare(polar, dataset, output):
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
    for name in ("__init__.py", "judge.py"):
        files["examples/cuda_operator/" + name] = (HERE / name).read_bytes()
    files["examples/__init__.py"] = b""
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
    provenance = {**revisions, "operator_backend": "cuda_cpp", "judge_device": "NVIDIA L20",
                  "generator_original_sha256": GENERATOR_SHA256,
                  "generator_change": "Guard the optional torch.npu seed hook; CPU random generation remains identical",
                  "files": {name: hashlib.sha256(raw).hexdigest() for name, raw in files.items()},
                  "archive_sha256": hashlib.sha256(output.read_bytes()).hexdigest()}
    output.with_suffix(".manifest.json").write_text(json.dumps(provenance, indent=2))
    print(json.dumps({"runtime_files": len(files), "operator_backend": "cuda_cpp", "archive_sha256": provenance["archive_sha256"]}))
