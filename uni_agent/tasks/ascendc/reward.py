"""Expose the fresh judge's score and performance measurements to verl loggers."""


def score(*, extra_info, **kwargs):
    result = extra_info["runner_reward_info"]
    context = result["reward_context"]
    metrics = dict(result["metrics"])
    for key in ("speedup_vs_torch", "cases_passed", "cases_total", "candidate_count", "distinct_candidates",
                "best_attempt", "best_candidate_reward", "episode_seconds", "judge_seconds"):
        if context.get(key) is not None:
            metrics[key] = float(context[key])
    if "skill_reads" in context:
        metrics["skill_read_count"] = len(context["skill_reads"])
    if "truncated" in context:
        metrics["truncated"] = float(context["truncated"])
    if "compile_ok" in context:
        metrics["compile_ok"] = float(context["compile_ok"])
    total, passed = context.get("cases_total"), context.get("cases_passed")
    if isinstance(total, int) and total > 0 and isinstance(passed, int):
        metrics["case_pass_rate"] = passed / total
        metrics["all_cases_passed"] = float(passed == total)
    return {**metrics, "score": float(result["reward"])}
