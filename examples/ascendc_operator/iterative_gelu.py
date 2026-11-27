"""Generate, measure, revise and independently rejudge the best GELU in one policy session."""
import json
import os
import re
from pathlib import Path
from uuid import uuid4

import httpx

from uni_agent.skills import SkillBundle
from .vector_build import validate
from .vector_task import skill_tool, submit

GENERATION_LIMIT = 40
OPTIMIZATION_LIMIT = 4
TARGET_SPEEDUP = 1.1
CHECK = {"name": "check_gelu", "description": "Compile the proposed AscendC vector body in isolation and check it on "
         "Ascend 910B2. Returns syntax diagnostics or seven per-case accuracy and timing measurements.",
         "input_schema": {"type": "object", "properties": {"source": {"type": "string",
         "description": "Only the requested intrinsic calls, separated by newlines."}}, "required": ["source"],
         "additionalProperties": False}}


def measurement(result, archive, seed):
    info = result.extra_info
    feedback = {"reward": result.reward, "passed": info["cases_passed"], "total": info["cases_total"],
                "speedup_vs_torch": info.get("speedup_vs_torch"), "error_type": info.get("error_type", ""),
                "diagnostic": info.get("error", "")}
    key = info.get("measurement_id")
    if key is None:
        if result.accuracy or not feedback["error_type"]:
            raise RuntimeError("Missing Polar diagnostic or measurement")
        return feedback
    if not re.fullmatch(r"[0-9a-f]{32}", key):
        raise ValueError("Unexpected measurement identifier")
    d = json.loads((archive / (key + ".json")).read_text())
    compiled = d["binary_sha256"] is not None
    if (d["seed"] != seed or d["source_sha256"] != info["source_sha256"]
            or d["binary_sha256"] != info["binary_sha256"] or d["physical_card"] not in range(4)
            or abs(d["reward"] - result.reward) > 1e-8 or len(d["cases"]) != (7 if compiled else 0)
            or not compiled and feedback["error_type"] != "compile_failed"):
        raise RuntimeError("Polar response does not match its archived device verdict")
    feedback.update(compiled=compiled, cases=d["cases"])
    if compiled:
        feedback["device"] = "Ascend910B2"
    return feedback


def source_key(source):
    try:
        return True, validate(source)
    except ValueError:
        return False, source.strip()


async def run_episode(*, session, raw_prompt, tools_kwargs, model_name, **_):
    seed = int(tools_kwargs["gelu"]["seed"])
    bundle = SkillBundle(os.environ["UNI_AGENT_SKILL_BUNDLE"])
    archive = Path(os.environ["GELU_VERDICT_DIR"])
    episode = uuid4().hex
    work = Path(os.environ["GELU_EPISODES_DIR"]) / episode
    work.mkdir(parents=True, exist_ok=False)
    messages = [dict(m) for m in raw_prompt]
    messages[-1]["content"] += (
        "\nYou have a persistent operator development session. Consult the cannbot skills as needed. "
        "Use check_gelu to submit just the vector source as a string. Read the actual compiler/device results, "
        "then revise the program. Syntax failures never reach the device. Once correct, improve measured latency. "
        "The harness keeps the highest ladder reward and rejudges its exact source independently at the end. "
        "The performance target is 1.1x PyTorch. The caller owns tiling, I/O, barriers and the launch ABI. "
        "Do not send explanations as kernel source.")
    tools = [skill_tool(bundle), CHECK]
    reads, history, cache = [], [], {}
    best = None
    optimizations = 0
    correct = False
    done = False

    async def evaluate(source):
        nonlocal best, correct, optimizations, done
        number = len(history) + 1
        phase = "optimization" if correct else "generation"
        if correct:
            optimizations += 1
        key = source_key(source)
        repeated = key in cache
        if not repeated:
            result = await submit(source, seed, episode=episode, phase="candidate", attempt=number)
            cache[key] = (result, measurement(result, archive, seed))
        result, feedback = cache[key]
        record = {"attempt": number, "phase": phase, "source": source, "repeated": repeated,
                  "score": result.reward, "polar": result.extra_info, "feedback": feedback}
        history.append(record)
        if best is None or result.reward > best["score"]:
            best = record
            (work / "best.ascpart").write_text(source)
        (work / f"candidate-{number:02}.json").write_text(json.dumps(record, ensure_ascii=False, allow_nan=False))
        correct = correct or bool(result.accuracy)
        speed = best["feedback"]["speedup_vs_torch"] or 0.0
        done = (correct and (speed >= TARGET_SPEEDUP or optimizations >= OPTIMIZATION_LIMIT)
                or not correct and number >= GENERATION_LIMIT)
        return {**feedback, "attempt": number, "repeated_source": repeated, "best_attempt": best["attempt"],
                "best_reward": best["score"], "best_source": best["source"], "task_complete": done,
                "next_step": "optimize latency with a changed candidate" if correct else "fix and resubmit the source"}

    async with httpx.AsyncClient(timeout=420, trust_env=False) as client:
        for _turn in range(350):
            response = await client.post(session.base_url + "/messages", json={"model": model_name,
                "max_tokens": 1536, "messages": messages, "tools": tools})
            response.raise_for_status()
            body = response.json()
            blocks = body["content"]
            messages.append({"role": "assistant", "content": blocks})
            calls = [b for b in blocks if b["type"] == "tool_use"]
            if not calls:
                text = "".join(b["text"] for b in blocks if b["type"] == "text")
                if not text.strip() and body.get("stop_reason") == "max_tokens":
                    break
                if len(text.encode()) > 8192:
                    feedback = "Source exceeds 8192 bytes. Call check_gelu with only your candidate."
                else:
                    feedback = json.dumps(await evaluate(text), ensure_ascii=False)
                messages.append({"role": "user", "content": feedback})
            else:
                answers = []
                for call in calls:
                    name, arguments = call["name"], call["input"]
                    if done:
                        break
                    if name == "read_skill":
                        try:
                            data = bundle.read(**arguments)
                            reads.append(arguments)
                        except (TypeError, ValueError) as exc:
                            data = {"error": str(exc)}
                    elif name == "check_gelu" and isinstance(arguments.get("source"), str):
                        source = arguments["source"]
                        data = (await evaluate(source) if len(source.encode()) <= 8192
                                else {"error": "Source exceeds 8192 bytes; send only the vector body."})
                    else:
                        data = {"error": "Use read_skill or check_gelu(source)."}
                    answers.append({"type": "tool_result", "tool_use_id": call["id"],
                                    "content": json.dumps(data, ensure_ascii=False, allow_nan=False)})
                messages.append({"role": "user", "content": answers})
            if done:
                break
    if not history:
        await evaluate("")
    # The terminal score is a fresh measurement even when several attempts share source.
    final = await submit(best["source"], seed, episode=episode, phase="final", attempt=best["attempt"])
    feedback = measurement(final, archive, seed)
    if final.extra_info.get("source_sha256") != best["polar"].get("source_sha256"):
        raise RuntimeError("The final judge rebuilt a different source")
    final.extra_info.update(skill_reads=reads, skill_commit=bundle.commit, episode=episode,
                            candidate_count=len(history), distinct_candidates=len(cache),
                            best_attempt=best["attempt"], best_candidate_reward=best["score"])
    report = {"episode": episode, "session_id": session.session_id, "seed": seed,
              "score": final.reward, "feedback": feedback, "judge": final.extra_info}
    (work / "final.json").write_text(json.dumps(report, ensure_ascii=False, allow_nan=False))
    return final
