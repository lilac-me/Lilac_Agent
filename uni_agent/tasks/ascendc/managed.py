"""Convert a completed platform-hosted Polar T2A judgment into a task outcome."""
from __future__ import annotations

import math
import re

from uni_agent.tasks.base import TaskResult


def managed_judge_result(record: dict, *, job_id: str, candidate_sha256: str, seed: int,
                         expected_cases: int = 7, task_sha256: str | None = None,
                         operator_backend: str | None = None, judge_device: str | None = None) -> TaskResult:
    """The controller supplies a record retrieved from its own independent judge job."""
    from polar.trajectory.evaluator.operator_reward import candidate_reward_from_metrics

    if not job_id or re.fullmatch(r"[a-f0-9]{64}", candidate_sha256) is None:
        raise ValueError("Expected a job identifier and a SHA-256 digest")
    metrics = record["metrics"]
    if operator_backend is not None:
        if metrics.get("operator_backend") != operator_backend or metrics.get("device_name") != judge_device:
            raise ValueError("The judge backend/device differs from the requested target")
    if type(expected_cases) is not int or expected_cases < 1:
        raise ValueError("Expected a positive workload count")
    if task_sha256 is not None and record.get("task_sha256") != task_sha256:
        raise ValueError("The judge used a different task definition or workload set")
    if (record.get("seed") != seed or record.get("candidate_sha256") != candidate_sha256
            or metrics.get("evaluated_candidate_sha256") != candidate_sha256):
        raise ValueError("The managed Polar judgment belongs to a different candidate or seed")
    score = candidate_reward_from_metrics(metrics, "correctness_banded")
    supplied = record.get("ladder_reward")
    if (score is None or record.get("infrastructure_failure") is not False
            or type(supplied) not in (int, float) or not math.isclose(score, supplied, abs_tol=1e-9)):
        raise RuntimeError("Incomplete or inconsistent independent Polar judgment")
    passed, total = metrics.get("cases_passed"), metrics.get("cases_total")
    correct = metrics.get("correctness_ok")
    if type(correct) is not bool:
        raise ValueError("Missing Polar correctness label")
    case_oks = record.get("case_oks")
    if case_oks is not None:
        if (not isinstance(case_oks, list) or len(case_oks) != expected_cases
                or any(type(v) is not bool for v in case_oks) or correct != all(case_oks)):
            raise ValueError("Invalid independent Polar verification report")
        if passed is None and total is None:
            passed, total = sum(case_oks), len(case_oks)
        elif (passed, total) != (sum(case_oks), len(case_oks)):
            raise ValueError("Case counts disagree between the independent judge's two reports")
    if not (passed is None and total is None):
        if type(total) is not int or total != expected_cases or type(passed) is not int or not 0 <= passed <= total:
            raise ValueError("Invalid operator pass counts")
    if correct and (total != expected_cases or passed != total):
        raise ValueError("Missing successful cases for the complete workload set")
    perf = metrics.get("perf_data") or {}
    return TaskResult(reward=score, accuracy=float(correct), finished=True, extra_info={
        "polar_job_id": job_id, "candidate_sha256": candidate_sha256, "gelu_seed": seed,
        "workload_seed": seed, "task_sha256": task_sha256,
        "cases_passed": passed, "cases_total": total, "speedup_vs_torch": perf.get("speedup_vs_torch"),
        "error_type": metrics.get("error_type"),
        **({"operator_backend": operator_backend, "judge_device": judge_device} if operator_backend else {}),
    })
