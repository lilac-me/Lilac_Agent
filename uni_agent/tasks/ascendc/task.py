"""Run one AscendC generation episode using Uni-Agent inference and a Polar judge."""

from __future__ import annotations

import asyncio
import logging
import math
import os
import re
from uuid import uuid4

import httpx
from pydantic import Field

from uni_agent.tasks.base import Task, TaskConfig, TaskResult
from uni_agent.tasks.registry import register_task

logger = logging.getLogger(__name__)
PROFILE = "uni_agent_ascendc"


def operator_name(value: object) -> str:
    # Polar interpolates this stem into paths and shell commands on the sandbox.
    if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", value):
        raise ValueError("AscendC op_name must be a shell-safe file stem")
    return value


class AscendCTaskConfig(TaskConfig):
    # Polar creates and tears down both the agent and judge containers.
    sandbox: None = None
    poll_seconds: float = Field(default=3, gt=0)
    # Includes time in the queue, the agent budget and the independent judge budget.
    wait_seconds: float = Field(default=32400, gt=0)


def _judge_result(status: dict, task_id: str, op_name: str) -> TaskResult:
    results = status.get("results", [])
    if status.get("task_id") != task_id or status.get("status") != "completed" or len(results) != 1:
        raise RuntimeError(f"Polar task {task_id} ended without one completed sample")
    session = results[0]
    trajectory = session["trajectory"]
    if session.get("task_id") != task_id or session["status"] != "COMPLETED" or trajectory["status"] != "COMPLETED":
        raise RuntimeError(f"Polar session {session.get('session_id')} failed: {session.get('error')}")
    meta = trajectory["metadata"]
    judge = meta.get("evaluation", {})
    if (meta.get("external_trajectory_owner") != "uni_agent" or trajectory.get("traces")
        or judge.get("strategy") != "operator_judge" or judge.get("op_name") != op_name
        or judge.get("reward_scheme") != "correctness_banded"):
        raise RuntimeError(f"Polar task {task_id} returned an incompatible judge or trajectory")
    correct = judge.get("metrics", {}).get("correctness_ok")
    reward = judge.get("outcome_reward")
    if type(correct) is not bool or type(reward) not in (float, int) or not math.isfinite(reward):
        raise RuntimeError(f"Polar task {task_id} has no terminal correctness label or score")
    low, high = (0.9, 1.0) if correct else (0.0, 0.1)
    if not low <= reward <= high:
        raise RuntimeError(f"Polar task {task_id} returned a score outside its correctness band")
    info = {key: judge.get(key) for key in ("speedup_vs_torch", "cases_passed", "cases_total", "submission_used")}
    reason = meta.get("termination_reason")
    truncated = reason in {"agent_max_turns_exceeded", "agent_context_limit_exceeded",
                           "agent_output_limit_exceeded", "agent_time_budget_exceeded", "pipeline_budget_exceeded"}
    return TaskResult(reward=float(reward), accuracy=float(correct), finished=not truncated,
                      extra_info={**info, "polar_task_id": task_id, "polar_session_id": session["session_id"],
                                  "truncated": truncated, "stop_reason": reason})


async def _run_polar(client: httpx.AsyncClient, payload: dict, poll_seconds: float) -> dict:
    task_id = payload["task_id"]
    response = await client.post("rollout/operator_samples/submit", json=payload)
    response.raise_for_status()
    if response.json().get("task_id") != task_id:
        raise RuntimeError("Polar acknowledged a different task ID")
    while True:
        try:
            response = await client.get(f"rollout/task/{task_id}")
        except httpx.TransportError:
            # Polling is idempotent. Keep the same sandbox and trajectory through a brief disconnect.
            await asyncio.sleep(poll_seconds)
            continue
        if response.status_code in (502, 503, 504):
            await asyncio.sleep(poll_seconds)
            continue
        response.raise_for_status()
        status = response.json()
        if status["status"] != "running":
            return status
        await asyncio.sleep(poll_seconds)


@register_task("ascendc_operator")
class AscendCOperatorTask(Task):
    config_model = AscendCTaskConfig

    async def run(self) -> TaskResult:
        cfg = self.config
        if cfg.agent.name != "claude_code":
            raise ValueError("The AscendC Polar profile uses the Claude Code harness")
        op_name = operator_name(cfg.metadata.get("op_name"))
        if len(cfg.prompt) != 1 or cfg.prompt[0].get("role") != "user":
            raise ValueError("AscendC requires the original single user instruction")
        instruction = cfg.prompt[0]["content"]
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("AscendC requires a nonempty text instruction")
        model = cfg.agent.model
        gateway = httpx.URL(model.base_url or "")
        if (gateway.scheme not in {"http", "https"} or not gateway.host or gateway.query or gateway.fragment
            or gateway.userinfo or not re.fullmatch(r".*/sessions/[A-Za-z0-9_.-]+/v1", gateway.path)
            or not model.model_name):
            raise ValueError("AscendC requires a live Uni-Agent session URL and served model name")
        task_id = f"ua-ascendc-{uuid4().hex}"
        payload = {
            "task_id": task_id, "profile": PROFILE, "num_samples": 1,
            "instruction": instruction, "sample": {"op_name": op_name},
            "metadata": {"uni_agent_endpoint": str(gateway).removesuffix("/v1"), "uni_agent_model": model.model_name},
        }
        if "gelu_seed" in cfg.metadata:
            seed = cfg.metadata["gelu_seed"]
            if type(seed) is not int or not 0 <= seed <= 2**31 - 1:
                raise ValueError("Invalid GELU workload seed")
            payload["metadata"]["gelu_seed"] = seed
        # Service routing is owned by the deployment. Dataset rows carry only the operator identity.
        async with httpx.AsyncClient(base_url=os.environ["UNI_AGENT_POLAR_URL"], timeout=15, trust_env=False) as client:
            try:
                status = await asyncio.wait_for(_run_polar(client, payload, cfg.poll_seconds), cfg.wait_seconds)
            except (Exception, asyncio.CancelledError):
                # Submission can reach the server even when its acknowledgement is lost.
                try:
                    cancel = await client.post("rollout/admin/tasks/cancel",
                                               json={"task_ids": [task_id], "reason": "policy_cutoff"})
                    cancel.raise_for_status()
                except httpx.HTTPError:
                    logger.exception("Polar cancellation not acknowledged for %s", task_id)
                raise
        return _judge_result(status, task_id, op_name)
