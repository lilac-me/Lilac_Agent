"""Generate AscendC source in a Uni-Agent session and return the real Polar fresh-judge reward."""
import asyncio
import json
import os
from uuid import uuid4

import httpx

from uni_agent.skills import SkillBundle
from uni_agent.tasks.ascendc.task import _judge_result, _run_polar


def instruction(variant=0):
    contexts = (
        "Prioritize reference accuracy on negative as well as positive inputs.",
        "Use scratch registers economically and preserve the input.",
        "Support fp16, bf16 and fp32 inputs via the caller's fp32 vector tile.",
        "Outputs will be compared elementwise to the default PyTorch GELU.",
        "Avoid loss of precision for inputs close to zero.",
        "Implement the exact definition with a short vector program.",
    )
    return ("Implement GELU(x)=0.5*x*(1+erf(x/sqrt(2))) for Ascend 910B in AscendC. "
            + contexts[variant % len(contexts)] +
            " A tile is loaded in LocalTensor<float> x. Write the result to y; t0,t1,t2,t3 are distinct scratch "
            "LocalTensor<float> buffers. n is the vector length. Output at most 16 straight-line C++ statements, "
            "one call per line. Use only AscendC::Muls(dst,src,float_literal,n), AscendC::Adds(dst,src,float_literal,n), "
            "AscendC::Mul(dst,lhs,rhs,n), AscendC::Add(dst,lhs,rhs,n), or AscendC::Erf(dst,src,n). "
            "Use separate tensors for Erf input/output. Preserve x. The host provides all barriers and memory transfers. "
            "Output only the intrinsic calls. Numeric literals must be decimal constants; no divisions or expressions.")


async def submit(source, seed, *, episode=None, phase=None, attempt=None):
    task_id = "ua-gelu-" + uuid4().hex
    payload = {"task_id": task_id, "num_samples": 1, "profile": "gelu_vector", "sample": {"op_name": "Gelu"},
               "instruction": source, "metadata": {"gelu_seed": int(seed)}}
    if episode is not None:
        payload["metadata"].update(gelu_episode=episode, gelu_phase=phase, gelu_attempt=attempt)
    url = os.environ["GELU_POLAR_URL"]
    async with httpx.AsyncClient(base_url=url, timeout=12, trust_env=False) as client:
        try:
            status = await asyncio.wait_for(_run_polar(client, payload, 1.0), 450)
        except (Exception, asyncio.CancelledError):
            await client.post("rollout/admin/tasks/cancel", json={"task_ids": [task_id], "reason": "policy_cutoff"})
            raise
    result = _judge_result(status, task_id, "Gelu")
    if not result.extra_info.get("submission_used"):
        raise RuntimeError("Polar did not receive the submitted kernel source")
    metrics = status["results"][0]["trajectory"]["metadata"]["evaluation"]["metrics"]
    for field in ("measurement_id", "physical_card", "source_sha256", "binary_sha256", "error_type", "error"):
        if field in metrics:
            result.extra_info[field] = metrics[field]
    return result


def skill_tool(bundle):
    catalog = "\n".join(f"{name}: {meta['description']}" for name, meta in bundle.skills.items())
    return {"name": "read_skill", "description": "Read developer documentation on demand. "
            "Start with SKILL.md and follow its relative Markdown references. Available skills:\n" + catalog,
            "input_schema": {"type": "object", "properties": {
                "skill": {"type": "string", "enum": list(bundle.skills)},
                "path": {"type": "string", "description": "Relative Markdown path; defaults to SKILL.md"},
                "offset": {"type": "integer", "minimum": 0}}, "required": ["skill"], "additionalProperties": False}}


async def generate(client, url, model_name, raw_prompt, bundle):
    messages = list(raw_prompt)
    request = {"model": model_name, "messages": messages, "max_tokens": 384}
    reads = []
    if bundle:
        request["tools"] = [skill_tool(bundle)]
    for turn in range(4):
        response = await client.post(url, json=request)
        response.raise_for_status()
        content = response.json()["content"]
        calls = [block for block in content if block["type"] == "tool_use"]
        if not calls or not bundle or turn == 3:
            source = "".join(block["text"] for block in content if block["type"] == "text")
            if calls and not source:
                source = json.dumps(content, ensure_ascii=False)
            return source, reads
        messages.append({"role": "assistant", "content": content})
        replies = []
        for call in calls:
            try:
                if call["name"] != "read_skill" or len(reads) >= 3:
                    raise ValueError("Skill reads exhausted or unknown tool. Return the kernel source.")
                page = bundle.read(**call["input"])
                reads.append(dict(call["input"]))
                reply = {"content": json.dumps(page, ensure_ascii=False)}
            except (ValueError, TypeError) as exc:
                reply = {"content": str(exc), "is_error": True}
            if turn == 2 or len(reads) >= 3:
                reply["content"] += "\nThe read budget is exhausted. Return only the requested kernel source."
            replies.append({"type": "tool_result", "tool_use_id": call["id"], **reply})
        messages.append({"role": "user", "content": replies})


async def run_episode(*, session, raw_prompt, tools_kwargs, model_name, **_):
    path = os.environ.get("UNI_AGENT_SKILL_BUNDLE")
    bundle = SkillBundle(path) if path else None
    async with httpx.AsyncClient(timeout=240, trust_env=False) as client:
        source, reads = await generate(client, session.base_url + "/messages", model_name, raw_prompt, bundle)
    result = await submit(source, tools_kwargs["gelu"]["seed"])
    if bundle:
        result.extra_info.update(skill_commit=bundle.commit, skill_reads=reads)
    return result


def prepare_data(directory):
    import pyarrow as pa
    import pyarrow.parquet as pq
    directory.mkdir(parents=True, exist_ok=True)
    for split, n, seed in (("train", 30, 22000), ("val", 6, 92000)):
        rows = [{"agent_name": "task", "data_source": "ascendc_gelu_vector",
                 "prompt": [{"role": "user", "content": instruction(i)}],
                 "reward_model": {"style": "rule", "ground_truth": "Gelu"},
                 "extra_info": {"index": i, "tools_kwargs": {"gelu": {"seed": seed+i*71}}}} for i in range(n)]
        pq.write_table(pa.Table.from_pylist(rows), directory / (split + ".parquet"))


if __name__ == "__main__":
    import sys
    from pathlib import Path
    if sys.argv[1] == "prepare":
        prepare_data(Path(sys.argv[2]))
    else:
        source = Path(sys.argv[2]).read_text()
        result = asyncio.run(submit(source, 2900))
        print(json.dumps({"reward": result.reward, "accuracy": result.accuracy, "extra_info": result.extra_info}))
