"""Render immutable Polar references without executing dataset code on the driver."""
from __future__ import annotations

import ast
import json
import re

from .dataset import verify_task


def reference_source(task, *, backend="ascendc"):
    if backend not in {"ascendc", "cuda_cpp"}:
        raise ValueError("Unknown reference backend")
    verify_task(task)
    definition = task["definition"]
    reference = definition["reference"]
    if backend == "cuda_cpp":
        from examples.cuda_operator.prepare import validate_reference
        validate_reference(reference)
    run = next(node for node in ast.parse(reference).body if isinstance(node, ast.FunctionDef) and node.name == "run")
    args = run.args
    if args.vararg or args.kwarg or args.posonlyargs:
        raise ValueError(f"{task['op_name']}: explicit forward signature required")
    declared = [arg.arg for arg in args.args + args.kwonlyargs]
    defaults = dict(zip([arg.arg for arg in args.args[-len(args.defaults):]], args.defaults)) if args.defaults else {}
    defaults.update({arg.arg: value for arg, value in zip(args.kwonlyargs, args.kw_defaults) if value is not None})
    # The pinned dataset uses camelCase and these two documented semantic aliases.
    aliases = {"input_predictions": "input", "target_labels": "target"}
    normalize = lambda name: re.sub("_", "", name).lower()
    binding = {}
    for argument in declared:
        matches = [name for name in definition["inputs"] if normalize(name) == normalize(aliases.get(argument, argument))]
        if len(matches) == 1:
            binding[argument] = matches[0]
        elif argument not in defaults:
            raise ValueError(f"{task['op_name']}: cannot bind required reference argument {argument}")
    if set(binding.values()) != set(definition["inputs"]):
        raise ValueError(f"{task['op_name']}: reference signature differs from definition.inputs")
    # Definition order is the upstream generator's positional order. Keyword
    # forwarding preserves keyword-only arguments in the original run function.
    inputs = list(definition["inputs"])
    signature = ", ".join(inputs)
    call = ", ".join(f"{argument}={name}" for argument, name in binding.items())
    count = len(definition["outputs"])
    annotation = "torch.Tensor" if count == 1 else "tuple[" + ", ".join(["torch.Tensor"] * count) + "]"
    body = f"return run({call})" if count == 1 else (
        f"outputs = run({call})\n        return " + ", ".join(f"outputs[{i}]" for i in range(count)))
    embedded = repr(json.dumps({"definition": definition, "workloads": task["workloads"]}))
    return reference.rstrip() + f'''

class Model(torch.nn.Module):
    def forward(self, {signature}) -> {annotation}:
        {body}

def get_init_inputs():
    return []

def get_input_groups():
    # Runs only inside the isolated native judge, never during catalog discovery.
    import json
    import os
    {"import torch_npu" if backend == "ascendc" else "# CUDA judge uses the pinned CPU input generator without torch_npu."}
    from npu_kernelbench.data.definition import Definition
    from npu_kernelbench.data.workload import Workload
    from npu_kernelbench.evaluator.generator import gen_inputs
    spec = json.loads({embedded})
    definition = Definition.model_validate(spec["definition"])
    custom = globals().get(definition.custom_inputs_entrypoint) if definition.custom_inputs_entrypoint else None
    seed = int(os.environ["UNI_AGENT_WORKLOAD_SEED"])
    return [gen_inputs(definition, Workload.model_validate(case), "cpu", seed=seed+i,
                       custom_inputs_fn=custom) for i, case in enumerate(spec["workloads"])]
'''


def case_sidecars(task):
    """Preserve workload identity/tolerance and Polar's named input descriptors.

    Custom generators stay custom; they are not silently replaced with random
    tensors. Actual inputs always come from the original gen_inputs function.
    """
    scalar_names = {name for case in task["workloads"]
                    for name, spec in (case.get("inputs") or {}).items()
                    if spec is not None and spec["type"] == "scalar"}
    for case in task["workloads"]:
        descriptors = []
        for name, default in task["definition"]["inputs"].items():
            spec = (case.get("inputs") or {}).get(name)
            if spec is None:
                value = ({"type": "attr", "value": None} if name in scalar_names else
                         {"type": "tensor", "required": False})
            elif spec["type"] == "scalar":
                value = {"type": "attr", "value": spec["value"]}
            elif spec["type"] == "tensor_list":
                value = {"type": "tensor_list", "value": [
                    {"shape": shape, "dtype": spec["dtype"]} for shape in spec["shapes"]]}
            elif spec["type"] == "safetensors":
                raise ValueError("External safetensors must be staged and hashed by a site adapter")
            else:
                value = {"type": "tensor", "required": True,
                         "shape": spec.get("shape", default.get("shape")),
                         "dtype": spec.get("dtype", default.get("dtype"))}
            descriptors.append({"name": name, **value})
        yield {"uuid": case["uuid"], "inputs": descriptors, "tolerance": case["tolerance"]}
