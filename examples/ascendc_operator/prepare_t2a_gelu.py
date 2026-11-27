"""Prepare PyTorch GELU, real KernelGen inputs and the original Polar T2A project workflow."""
import argparse
import hashlib
import json
import runpy
import subprocess
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import torch
import yaml
from npu_kernelbench.data.definition import Definition
from npu_kernelbench.data.workload import Workload
from npu_kernelbench.evaluator.generator import gen_inputs
from polar.config import TopologyConfig

from .prepare_data import convert
from .prepare_topology import bind_topology


MODEL = '''
class Model(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return run(x)


def get_init_inputs():
    return []


def get_input_groups():
    import json
    import os
    from pathlib import Path

    root = Path(os.environ["UNI_AGENT_GELU_INPUT_DIR"])
    groups = []
    with (root / "Gelu.tensor-data").open("rb") as values:
        for line in (root / "Gelu.json").read_text().splitlines():
            case = json.loads(line)
            x = case["inputs"][0]
            data = bytearray(values.read(case["nbytes"]))
            groups.append([torch.frombuffer(data, dtype=getattr(torch, x["dtype"])).reshape(x["shape"])])
        if values.read(1):
            raise ValueError("Unexpected trailing GELU input data")
    return groups
'''


def prepare(spec, polar, topology, out):
    out.mkdir(parents=True, exist_ok=False)
    assets = out / "assets"
    assets.mkdir()
    definition = Definition.model_validate_json((spec / "definition.json").read_text())
    cases = [Workload.model_validate_json(s) for s in (spec / "workload.jsonl").read_text().splitlines() if s.strip()]
    if definition.name != "Gelu" or len(cases) != 7:
        raise ValueError("Expected the official KernelGen GELU and seven workloads")
    reference = definition.reference
    model_text = reference.rstrip() + "\n\n" + MODEL.lstrip()
    (assets / "Gelu.py").write_text(model_text)
    canonical = polar / "operator_runtime_t2a"
    role = canonical / "CLAUDE.md"
    role_info = yaml.safe_load(role.read_text().split("---", 2)[1])
    if role_info["name"] != "tilelang2ascendc-kernel-generator" or "tilelang2ascend-translator" not in role_info["skills"]:
        raise ValueError("Expected Polar's cannbot-derived T2A generator and translator")
    for name in role_info["skills"]:
        if not (canonical / "skills" / name / "SKILL.md").is_file():
            raise ValueError(f"Missing generation workflow skill {name}")
    native_instruction = runpy.run_path(str(polar / "deploy/ascend_operator/gen_ascendc_tasks.py"))["_instruction"]
    prompt = ("Generate an AscendC kernel implementing the following PyTorch reference.\n\n```python\n"
              + reference.rstrip() + "\n```\n\n" + native_instruction("Gelu", "input/Gelu.py"))
    input_hashes = {}
    common_cases = []
    for split, size, first in (("train", 30, 22000), ("val", 6, 92000)):
        rows = []
        for index in range(size):
            seed = first + index * 71
            folder = assets / "input_sets" / str(seed)
            folder.mkdir(parents=True)
            data_file = folder / "Gelu.tensor-data"
            descriptions = []
            with data_file.open("wb") as f:
                for i, case in enumerate(cases):
                    (x,) = gen_inputs(definition, case, "cpu", seed=seed+i)
                    raw = x.contiguous().view(torch.uint8).numpy().tobytes()
                    f.write(raw)
                    descriptions.append({"uuid": case.uuid, "tolerance": case.tolerance.model_dump(),
                        "inputs": [{"name": "x", "type": "tensor", "required": True, "shape": list(x.shape),
                                    "dtype": str(x.dtype).removeprefix("torch.")}], "nbytes": len(raw)})
            if not common_cases:
                common_cases = descriptions
                (assets / "Gelu.json").write_text("".join(json.dumps(c) + "\n" for c in descriptions))
            if descriptions != common_cases:
                raise ValueError("Workload identity changed between random seeds")
            input_hashes[str(seed)] = hashlib.sha256(data_file.read_bytes()).hexdigest()
            rows.append(convert({"prompt": [{"role": "user", "content": prompt}],
                                 "metadata": {"op_name": "Gelu", "operator_backend": "ascendc",
                                              "gelu_seed": seed}}, index))
        pq.write_table(pa.Table.from_pylist(rows), out / (split + ".parquet"))
    config = bind_topology(yaml.safe_load(topology.read_text()), assets, "operator_npu")
    profile = config["rollout"]["operator_profiles"]["uni_agent_ascendc"]
    for runtime in (profile["runtime"], profile["evaluator"]["runtime"]):
        input_dir = runtime["workdir"].rstrip("/") + "/input"
        runtime["env"]["UNI_AGENT_GELU_INPUT_DIR"] = input_dir
        runtime["env"]["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] = "262144"
        for field in ("prepare", "eval_prepare"):
            actions = runtime.get(field, [])
            i = next((i for i,a in enumerate(actions) if a.get("target", "").endswith("/input/{op_name}.py")), None)
            if i is not None:
                actions.insert(i+1, {"type": "upload_file", "source": str(assets / "input_sets" / "{metadata.gelu_seed}" / "Gelu.tensor-data"),
                                     "target": input_dir + "/Gelu.tensor-data"})
    TopologyConfig.model_validate(config)
    (out / "topology.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    (out / "first-prompt.txt").write_text(prompt)
    policy = {"generator": role_info["name"], "project_skills": role_info["skills"],
              "polar_commit": subprocess.check_output(["git", "-C", str(polar), "rev-parse", "HEAD"], text=True).strip(),
              "role_sha256": hashlib.sha256(role.read_bytes()).hexdigest(),
              "reference_sha256": hashlib.sha256(reference.encode()).hexdigest(), "input_sha256": input_hashes}
    (out / "manifest.json").write_text(json.dumps(policy, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("spec", "polar", "topology", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    prepare(args.spec, args.polar, args.topology, args.output)
