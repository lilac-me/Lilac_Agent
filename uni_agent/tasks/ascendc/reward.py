"""Expose the fresh judge's score and performance measurements to verl loggers."""


def score(*, extra_info, **kwargs):
    result = extra_info["runner_reward_info"]
    context = result["reward_context"]
    metrics = dict(result["metrics"])
    for key in ("speedup_vs_torch", "cases_passed", "cases_total"):
        if context.get(key) is not None:
            metrics[key] = float(context[key])
    return {**metrics, "score": float(result["reward"])}
