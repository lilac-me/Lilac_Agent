"""Bounded GELU policy task for qualifying the RL loop on a leased Ascend device."""
import argparse
import asyncio
import json
import math
import os
import sys
from pathlib import Path


def instruction(scale):
    return (
        f"Fit GELU(x) with 0.5*x*(1+tanh(a*z+b*z*z*z)), where z=x/{scale}. "
        "Choose coefficients for low mean absolute error on fp16, bf16 and fp32 inputs. "
        "You may choose a,b in [0,8]. Reply only with a JSON object containing numbers "
        "under the keys a and b. Do not write code or an explanation."
    )


def coefficients(answer):
    text = answer.rsplit("</think>", 1)[-1].strip()
    if text.startswith("```json\n") and text.endswith("```"):
        text = text[8:-3].strip()
    try:
        pair = json.loads(text)
    except ValueError:
        return None
    if not isinstance(pair, dict) or set(pair) != {"a", "b"}:
        return None
    if any(type(v) not in (int, float) or not 0 <= v <= 8 for v in pair.values()):
        return None
    return pair


def evaluate(spec_dir, a, b, scale, seed):
    import torch
    import torch_npu  # register the device backend
    from npu_kernelbench.data.definition import Definition
    from npu_kernelbench.data.workload import Workload
    from npu_kernelbench.evaluator.generator import gen_inputs

    card = os.environ["ASCEND_RT_VISIBLE_DEVICES"]
    if card not in ("0", "1", "2", "3") or torch.npu.device_count() != 1:
        raise RuntimeError(f"Unexpected evaluator device lease {card}")
    spec = Definition.model_validate_json((spec_dir / "definition.json").read_text())
    expected_reference = "import torch\n\ndef run(x):\n    return torch.nn.functional.gelu(x)"
    if spec.reference.strip() != expected_reference:
        raise ValueError("Unexpected official GELU definition")
    cases = [Workload.model_validate_json(s) for s in (spec_dir / "workload.jsonl").read_text().splitlines() if s.strip()]
    if len(cases) != 7:
        raise ValueError("Expected seven official GELU workloads")
    errors, passed = [], 0
    with torch.inference_mode():
        for index, case in enumerate(cases):
            (x,) = gen_inputs(spec, case, "cpu", seed=seed + index)
            expected = torch.nn.functional.gelu(x).float()
            device_x = x.to("npu:0").float()
            z = device_x / scale
            actual = (0.5 * device_x * (1 + torch.tanh(a * z + b * z.pow(3)))).to(x.dtype).float().cpu()
            error = (actual - expected).abs().mean().item()
            if not math.isfinite(error):
                raise RuntimeError("Nonfinite error in GELU evaluation")
            errors.append(error)
            matched = torch.isclose(actual, expected, atol=case.tolerance.max_atol, rtol=case.tolerance.max_rtol)
            passed += int(matched.float().mean().item() >= case.tolerance.required_matched_ratio)
    mae = sum(errors) / len(errors)
    return {"reward": 1 / (1 + 1000 * mae), "mean_case_mae": mae, "cases_passed": passed,
            "cases_total": len(cases), "physical_card": int(card)}


async def run_episode(*, session, raw_prompt, tools_kwargs, model_name, **_):
    import httpx
    from uni_agent.tasks.base import TaskResult

    settings = tools_kwargs["gelu"]
    scale = float(settings["scale"])
    if not 0.5 <= scale <= 4:
        raise ValueError("Unexpected prompt scale")
    async with httpx.AsyncClient(timeout=240, trust_env=False) as client:
        reply = await client.post(session.base_url + "/messages",
                                  json={"model": model_name, "messages": list(raw_prompt), "max_tokens": 384})
        reply.raise_for_status()
        answer = "".join(block["text"] for block in reply.json()["content"] if block["type"] == "text")
    pair = coefficients(answer)
    if pair is None:
        return TaskResult(reward=0, accuracy=0, finished=True, extra_info={"valid_action": False})
    # Only validated numeric scalars enter the trusted evaluator; no model text is executed.
    command = [sys.executable, os.environ["GELU_POLAR_LEASE"], "--pool", "0,1,2,3",
               "--lock-dir", os.environ["GELU_LOCK_DIR"], "--", sys.executable, str(Path(__file__).resolve()),
               "evaluate", "--a", str(pair["a"]), "--b", str(pair["b"]), "--scale", str(scale),
               "--seed", str(int(settings["seed"]))]
    process = await asyncio.create_subprocess_exec(*command, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    try:
        output, errors = await asyncio.wait_for(process.communicate(), timeout=300)
    finally:
        if process.returncode is None:
            process.terminate()
            await process.wait()
    if process.returncode:
        raise RuntimeError(f"Leased GELU evaluator exited {process.returncode}: {errors.decode(errors='replace')[-700:]}")
    measured = json.loads(next(line for line in reversed(output.splitlines()) if line.startswith(b"{")))
    return TaskResult(reward=measured["reward"], accuracy=measured["cases_passed"]/measured["cases_total"],
                      finished=True, extra_info={"valid_action": True, "coefficients": pair, **measured})


def write_data(output):
    import pyarrow as pa
    import pyarrow.parquet as pq

    output.mkdir(parents=True, exist_ok=True)
    for name, scales, seed in [("train", [0.7, 1.3, 2.25, 1.6, 2.7, 0.82], 500), ("val", [0.9, 1.4, 2.1], 8000)]:
        rows = []
        for i, scale in enumerate(scales):
            rows.append({"agent_name": "task", "data_source": "gelu_coefficients",
                         "prompt": [{"role": "user", "content": instruction(scale)}],
                         "reward_model": {"style": "rule", "ground_truth": "Gelu"},
                         "extra_info": {"index": i, "tools_kwargs": {"gelu": {"scale": scale, "seed": seed + 100*i}}}})
        pq.write_table(pa.Table.from_pylist(rows), output / f"{name}.parquet")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("prepare").add_argument("output", type=Path)
    check = sub.add_parser("evaluate")
    for field in ["a", "b", "scale"]:
        check.add_argument("--" + field, type=float, required=True)
    check.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        write_data(args.output)
    else:
        print(json.dumps(evaluate(Path(os.environ["GELU_SPEC_DIR"]), args.a, args.b, args.scale, args.seed)), flush=True)
