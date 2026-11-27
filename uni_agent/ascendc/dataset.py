"""KernelGen task catalog and separate SFT/agent-trajectory readers.

Catalog discovery parses JSON and Python syntax; it never executes reference code.
Reference execution belongs in the independently provisioned judge sandbox.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import io
import json
import re
import subprocess
from pathlib import Path


SCHEMA = 1
SAFE_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()


def materialized(path):
    with Path(path).open("rb") as stream:
        if stream.read(80).startswith(b"version https://git-lfs.github.com/spec/v1"):
            raise ValueError(f"Git LFS pointer, not data: {path}; fetch this path with git lfs pull --include")


def records(path):
    """Read JSON arrays/JSONL, optionally zstd compressed; preserve complete SFT records."""
    path = Path(path)
    materialized(path)
    with path.open("rb") as raw:
        if path.suffix == ".zst":
            import zstandard
            stream = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(raw), encoding="utf-8")
        else:
            stream = io.TextIOWrapper(raw, encoding="utf-8")
        with stream:
            first = ""
            while not first.strip():
                first = stream.readline()
                if not first:
                    return
            if first.lstrip().startswith("["):
                rows = json.loads(first + stream.read())
            else:
                import itertools
                rows = (json.loads(line) for line in itertools.chain([first], stream) if line.strip())
            for number, row in enumerate(rows, 1):
                if not isinstance(row, dict):
                    raise ValueError(f"{path}:{number}: expected an object")
                yield row


def sft_records(path, kind):
    for row in records(path):
        if kind == "alpaca":
            if not all(isinstance(row.get(k), str) for k in ("instruction", "input", "output")):
                raise ValueError("Alpaca requires string instruction, input and output")
        elif kind == "agent":
            messages = row.get("messages")
            if not isinstance(messages, list) or not messages:
                raise ValueError("Agent SFT requires nonempty OpenAI messages")
            if any(not isinstance(m, dict) or m.get("role") not in
                   {"system", "user", "assistant", "tool", "developer"} for m in messages):
                raise ValueError("Invalid agent message role")
        else:
            raise ValueError("SFT format must be alpaca or agent")
        yield row


def load_task(directory, root):
    directory, root = Path(directory).resolve(), Path(root).resolve()
    if not directory.is_relative_to(root):
        raise ValueError("Task is outside the dataset root")
    definition_path, workloads_path = directory / "definition.json", directory / "workload.jsonl"
    for path in (definition_path, workloads_path):
        if not path.resolve().is_relative_to(root):
            raise ValueError("Task asset escapes the dataset root")
        materialized(path)
    definition = json.loads(definition_path.read_text())
    workloads = list(records(workloads_path))
    name = definition["name"]
    if not isinstance(name, str) or not SAFE_NAME.fullmatch(name):
        raise ValueError(f"Unsupported operator identifier: {name!r}")
    tree = ast.parse(definition["reference"])
    if not any(isinstance(node, ast.FunctionDef) and node.name == "run" for node in tree.body):
        raise ValueError(f"{name}: reference must define run")
    if not definition.get("inputs") or not definition.get("outputs") or not workloads:
        raise ValueError(f"{name}: missing inputs, outputs or workloads")
    ids = [case.get("uuid") for case in workloads]
    if any(not isinstance(uid, str) or not uid for uid in ids) or len(set(ids)) != len(ids):
        raise ValueError(f"{name}: missing or duplicate workload identities")
    for case in workloads:
        if not isinstance(case.get("tolerance"), dict):
            raise ValueError(f"{name}: workload {case['uuid']} lacks numerical tolerance")
        for value in (case.get("inputs") or {}).values():
            if not isinstance(value, dict) or value.get("type") not in {
                "random", "scalar", "custom", "safetensors", "tensor_list"
            }:
                raise ValueError(f"{name}: unsupported input generator")
    task = {"schema_version": SCHEMA, "task_id": directory.relative_to(root).as_posix(),
            "op_name": name, "definition": definition, "workloads": workloads,
            "cases_total": len(workloads), "definition_sha256": digest(definition_path.read_bytes()),
            "workload_sha256": digest(workloads_path.read_bytes())}
    task["task_sha256"] = digest(canonical(task))
    return task


def verify_task(task):
    content = {key: value for key, value in task.items() if key != "task_sha256"}
    if task.get("schema_version") != SCHEMA or digest(canonical(content)) != task.get("task_sha256"):
        raise ValueError("Task manifest digest/schema mismatch")
    if not SAFE_NAME.fullmatch(task["op_name"]) or task["cases_total"] != len(task["workloads"]):
        raise ValueError("Task manifest identity/case count mismatch")
    return task


def discover(root):
    root = Path(root).resolve()
    tasks = [load_task(path.parent, root) for path in sorted(root.rglob("definition.json"))]
    if not tasks:
        raise ValueError(f"No executable task definitions under {root}. Use rl-seed-task/ for online RL; "
                         "dataset/ contains SFT records, not standalone judge tasks.")
    names = [task["op_name"] for task in tasks]
    if len(set(names)) != len(names):
        raise ValueError("Duplicate operator names; select a single benchmark family")
    return tasks


def split_tasks(tasks, *, fraction=0.1, seed=42):
    """Operator-disjoint deterministic split; no seed variants cross the boundary."""
    if len(tasks) < 2 or not 0 < fraction < 1:
        raise ValueError("Operator split needs at least two tasks and 0 < validation fraction < 1")
    ranked = sorted(tasks, key=lambda task: digest(f"{seed}:{task['task_id']}".encode()))
    nval = min(len(tasks) - 1, max(1, round(len(tasks) * fraction)))
    return ranked[nval:], ranked[:nval]


def rl_row(task, seed, index=0):
    verify_task(task)
    if type(seed) is not int or not 0 <= seed < 2**31:
        raise ValueError("workload_seed must be an integer in [0, 2**31)")
    name = task["op_name"]
    prompt = (f"Implement {name} as an AscendC kernel matching this PyTorch reference and its "
              f"{task['cases_total']} test cases. Follow CLAUDE.md and the installed cannbot skills. "
              "Iterate on real compiler and device feedback; retain the best measured version.\n\n"
              f"```python\n{task['definition']['reference'].rstrip()}\n```\n"
              f"Read input/{name}.json for workload specifications and tolerances.")
    metadata = {key: task[key] for key in ("task_id", "task_sha256", "op_name", "cases_total")}
    metadata["workload_seed"] = seed
    return {"agent_name": "task", "data_source": "ascendc_operator",
            "prompt": [{"role": "user", "content": prompt}],
            "reward_model": {"style": "rule", "ground_truth": name},
            "extra_info": {"index": index, "tools_kwargs": {"task": {
                "name": "ascendc_operator", "metadata": metadata}}}}


def revision(root):
    return subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--operators", nargs="+")
    args = cli.parse_args()
    tasks = discover(args.root)
    if args.operators:
        selected = set(args.operators)
        missing = selected - {task["op_name"] for task in tasks}
        if missing:
            raise ValueError(f"Unknown operators: {sorted(missing)}")
        tasks = [task for task in tasks if task["op_name"] in selected]
    with args.output.open("x") as stream:
        json.dump({"schema_version": SCHEMA, "source_commit": revision(args.root), "tasks": tasks},
                  stream, ensure_ascii=False, indent=2)
    print(json.dumps({"operators": len(tasks), "cases": sum(t["cases_total"] for t in tasks),
                      "catalog_sha256": digest(args.output.read_bytes())}))


if __name__ == "__main__":
    main()
