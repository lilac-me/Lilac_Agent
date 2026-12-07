"""Prepare a general KernelGen RL run, with frozen per-task Polar workspaces."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from uni_agent.ascendc.assets import case_sidecars, reference_source
from uni_agent.ascendc.dataset import discover, revision, rl_row, split_tasks


def prepare(root, polar, output, *, operators=None, seeds=4, split_seed=42, validation_fraction=0.1,
            split_by="operator", skill_bundle=None, sdk_root=None, backend="ascendc", judge_device=None):
    import pyarrow as pa
    import pyarrow.parquet as pq

    if backend not in {"ascendc", "cuda_cpp"}:
        raise ValueError("Unknown operator backend")
    if backend == "cuda_cpp" and (not operators or sdk_root):
        raise ValueError("CUDA v1 requires an explicit operator subset and no Ascend SDK")
    if backend == "cuda_cpp":
        from uni_agent.ascendc.devices import cuda_judge_device
        judge_device = cuda_judge_device(judge_device)
    elif judge_device is not None:
        raise ValueError("judge_device is only supported for CUDA tasks")
    tasks = discover(root)
    source_commit, polar_commit = revision(root), revision(polar)
    if operators:
        missing = set(operators) - {task["op_name"] for task in tasks}
        if missing:
            raise ValueError(f"Unknown operators: {sorted(missing)}")
        tasks = [task for task in tasks if task["op_name"] in operators]
    if type(seeds) is not int or seeds < 1 or seeds > 10000:
        raise ValueError("seeds must be between 1 and 10000")
    if split_by == "operator":
        train, val = split_tasks(tasks, fraction=validation_fraction, seed=split_seed)
    elif split_by == "seed":
        train = val = tasks
    else:
        raise ValueError("split_by must be operator or seed")
    # Validate every selected task before writing partial output.
    rendered = {task["task_sha256"]: (reference_source(task, backend=backend), list(case_sidecars(task))) for task in tasks}
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    canonical = Path(polar).resolve() / "operator_runtime_t2a"
    index = {}
    for task in tasks:
        task_root = output / "tasks" / task["task_sha256"]
        stage = task_root / "staging"
        inputs = stage / "input"
        inputs.mkdir(parents=True)
        text, cases = rendered[task["task_sha256"]]
        reference = inputs / (task["op_name"] + ".py")
        reference.write_text(text)
        reference.with_suffix(".json").write_text("".join(json.dumps(case) + "\n" for case in cases))
        if backend == "cuda_cpp":
            from examples.cuda_operator.prepare import stage_workspace
            stage_workspace(stage, task["op_name"], judge_device=judge_device)
        else:
            subprocess.run([sys.executable, str(canonical / "runtime/prepare_operator_workdir.py"),
                        "--backend", "ascendc", "--op-name", task["op_name"],
                        "--workdir", str(stage), "--canonical-root", str(canonical),
                        "--task-path", str(reference), "--only-project-skills", "--require-claude"], check=True,
                       stdout=subprocess.DEVNULL)
        # Skills/tools are immutable, shared by all tasks; projects remain per-task.
        shared = output / "shared"
        shared.mkdir(exist_ok=True)
        for name in (".claude", "tools", "CLAUDE.md"):
            source, target = stage / name, shared / name
            if not target.exists():
                shutil.move(str(source), target)
            elif source.is_dir():
                shutil.rmtree(source)
            elif source.exists():
                source.unlink()
            source.symlink_to(os.path.relpath(target, stage), target_is_directory=target.is_dir())
        (task_root / "task.json").write_text(json.dumps(task, ensure_ascii=False, indent=2))
        stage_hashes = {str(p.relative_to(stage)): hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in inputs.iterdir() if p.is_file()}
        index[task["task_id"]] = {"task_sha256": task["task_sha256"], "op_name": task["op_name"],
                                  "stage": str(stage.relative_to(output)), "reference_files": stage_hashes}
    if skill_bundle:
        from uni_agent.skills import SkillBundle
        bundle = SkillBundle(skill_bundle)
        for name in bundle.skills:
            destination = output / "shared/.claude/skills" / name
            if destination.exists():
                shutil.rmtree(destination)
            shutil.copytree(bundle.root / name, destination)
        shutil.copy2(bundle.root / "manifest.json", output / "shared/skill-bundle-manifest.json")
    if sdk_root:
        sdk_root = Path(sdk_root).resolve(strict=True)
        if not all((sdk_root / tree).is_dir() for tree in ("docs/api", "include", "examples", "impl")):
            raise ValueError("SDK snapshot must contain docs/api, include, examples and impl")
        destination = output / "shared/.claude/skills/ascendc-docs-search/references/asc-devkit"
        destination.symlink_to(sdk_root, target_is_directory=True)
    skills = {path.parent.name: hashlib.sha256(path.read_bytes()).hexdigest()
              for path in (output / "shared/.claude/skills").glob("*/SKILL.md")}
    required = ({"cuda-kernel-generation", "cuda-debugging", "cuda-performance"} if backend == "cuda_cpp"
                else {"tilelang2ascend-translator"})
    if not required.issubset(skills):
        raise ValueError("Missing required operator skills: " + str(sorted(required - skills.keys())))
    counts = {}
    for split, selected, first in (("train", train, 22000), ("val", val, 92000)):
        rows = [rl_row(task, first + i * 71, n * seeds + i)
                for n, task in enumerate(selected) for i in range(seeds)]
        if backend == "cuda_cpp":
            for row in rows:
                row["extra_info"]["tools_kwargs"]["task"]["metadata"].update(
                    operator_backend=backend, judge_device=judge_device)
                for message in row["prompt"]:
                    message["content"] = message["content"].replace("AscendC", "CUDA C++").replace("cannbot skills", "CUDA skills")
        pq.write_table(pa.Table.from_pylist(rows), output / (split + ".parquet"))
        counts[split] = len(rows)
    manifest = {"schema_version": 1, "source_commit": source_commit, "polar_commit": polar_commit,
                "split_by": split_by, "split_seed": split_seed, "tasks": index, "rows": counts,
                "train_tasks": [task["task_id"] for task in train], "val_tasks": [task["task_id"] for task in val],
                "skill_instruction_sha256": skills,
                "role_sha256": hashlib.sha256((output / "shared/CLAUDE.md").read_bytes()).hexdigest(),
                "sdk_root": str(sdk_root) if sdk_root else None}
    if backend == "cuda_cpp":
        manifest.update(operator_backend=backend, judge_device=judge_device)
    (output / "dataset-manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(json.dumps({"tasks": len(tasks), "rows": counts, "split_by": split_by, "output": str(output)}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Checkout's rl-seed-task directory")
    parser.add_argument("polar", type=Path)
    parser.add_argument("output", type=Path, help="New run directory on shared storage")
    parser.add_argument("--operators", nargs="+")
    parser.add_argument("--seeds", type=int, default=4)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--split-by", choices=["operator", "seed"], default="operator")
    parser.add_argument("--skill-bundle", type=Path, help="Optional versioned cannbot skill override bundle")
    parser.add_argument("--sdk-root", type=Path, help="Versioned CANN SDK reference snapshot")
    parser.add_argument("--backend", choices=["ascendc", "cuda_cpp"], default="ascendc")
    parser.add_argument("--judge-device", choices=["NVIDIA L20", "NVIDIA H20"])
    args = parser.parse_args()
    prepare(**vars(args))


if __name__ == "__main__":
    main()
