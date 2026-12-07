"""Package the pinned native evaluator and upstream input generator, without credentials."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile


def prepare(polar, dataset, output, *, backend="ascendc", judge_device=None):
    if backend == "cuda_cpp":
        from examples.cuda_operator.support import prepare as prepare_cuda
        return prepare_cuda(polar, dataset, output, judge_device=judge_device)
    if judge_device is not None:
        raise ValueError("judge_device is only supported for CUDA tasks")
    if backend != "ascendc":
        raise ValueError("Unknown support runtime backend")
    revisions = {name + "_commit": subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
                 for name, root in (("polar", polar), ("dataset", dataset))}
    canonical = polar / "operator_runtime_t2a"
    files = {}
    for directory, target in ((canonical / "tools", "tools"),
                              (dataset / "npu-kernelbench/src/npu_kernelbench", "npu-kernelbench/src/npu_kernelbench")):
        for path in directory.rglob("*"):
            if path.is_file() and not path.is_symlink() and "__pycache__" not in path.parts:
                files[target + "/" + path.relative_to(directory).as_posix()] = path
    for skill, names in {
        "tilelang2ascend-translator": ["build_ascendc.py", "evaluate_ascendc.sh", "validate_ascendc_impl.py", "verification_ascendc.py"],
        "ops-profiling": ["msprof_perf_summary.py", "msprof_profile_run.sh", "perf_summary.py"],
    }.items():
        for name in names:
            rel = f"skills/{skill}/scripts/{name}"
            files[rel] = canonical / rel
    files["operator_reward.py"] = polar / "src/polar/trajectory/evaluator/operator_reward.py"
    files["qualification.sh"] = Path(__file__).with_name("qualification.sh")
    with output.open("xb") as stream, tarfile.open(fileobj=stream, mode="w:xz") as archive:
        for name, path in sorted(files.items()):
            archive.add(path, arcname=name, recursive=False)
    provenance = {"files": {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in files.items()},
                  "archive_sha256": hashlib.sha256(output.read_bytes()).hexdigest()}
    provenance.update(revisions)
    output.with_suffix(".manifest.json").write_text(json.dumps(provenance, indent=2))
    print(json.dumps({"runtime_files": len(files), "archive_sha256": provenance["archive_sha256"]}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("polar", type=Path)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--backend", choices=["ascendc", "cuda_cpp"], default="ascendc")
    parser.add_argument("--judge-device", choices=["NVIDIA L20", "NVIDIA H20"])
    prepare(**vars(parser.parse_args()))
