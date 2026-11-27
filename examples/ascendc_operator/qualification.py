"""Validate real-device reward acceptance separately from full GELU correctness."""
import math
import re


def followed_initial_route(route, used):
    """Precision diagnostics always use two skills; DumpTensor is conditional."""
    if route["guidance"].startswith("D类"):
        ordered = iter(used)
        return all(skill in ordered for skill in ("ops-precision-standard", "ascendc-precision-debug"))
    return bool(set(used).intersection(route["skills"]))


def validate_qualification(record, source=None):
    metrics = record["metrics"]
    if not record.get("policy_tokens", 0) > 0:
        raise ValueError("Qualification has no sampled policy tokens")
    if source is not None and record.get("starting_sha256") != source["sha256"]:
        raise ValueError("Qualification uses a different initial source")
    if record.get("qualification_goal", "correctness") == "reward_signal":
        signal = record.get("reward_signal") or {}
        if not (signal.get("job_id") and signal["job_id"] != record.get("starting_judgment")
                and re.fullmatch(r"[a-f0-9]{64}", signal.get("candidate_sha256", ""))
                and signal.get("reward_parity_verified") is True
                and type(signal.get("score")) in (int, float) and math.isfinite(signal["score"])
                and signal["score"] > 0 and signal.get("cases_total") == 7
                and type(signal.get("cases_passed")) is int and 0 <= signal["cases_passed"] <= 7
                and record.get("signal_revised_source") is True and record.get("followed_skill_route") is True):
            raise ValueError("No independently scored policy revision with real GELU device feedback")
        if not (type(metrics.get("score")) in (int, float) and math.isfinite(metrics["score"])
                and metrics.get("cases_total") == 7 and record.get("final_reward_parity_verified") is True
                and type(record.get("truncated")) is bool):
            raise ValueError("Missing final reward, case coverage, or termination metadata")
        return
    if record.get("qualification_goal", "correctness") != "correctness":
        raise ValueError("Unknown qualification goal")
    if not (record.get("revised_source") and record.get("followed_skill_route")
            and record.get("truncated") is False and metrics.get("cases_passed") == 7
            and metrics.get("cases_total") == 7 and metrics.get("acc") == 1
            and metrics.get("score", 0) >= 0.9):
        raise ValueError("No independently confirmed skill-guided 7/7 repair")
