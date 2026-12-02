"""Live, restartable operator diagnostics; optimizer-step metrics use the reward adapter.

Live TensorBoard x-axis is finalized episode count, never mislabeled as update steps.
An event is counted once; missing/failed judgments are not converted into zero reward.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time


def snapshot(run):
    episodes = run / "managed-episodes"
    finals = []
    reasons = {}
    skills = 0
    candidates = 0
    for path in sorted(episodes.glob("*/final.json")):
        record = json.loads(path.read_text())
        finals.append(record)
        reason = record.get("stop_reason", "unknown")
        reasons[reason] = reasons.get(reason, 0) + 1
        skills += len(record.get("skill_reads", []))
        candidates += record.get("distinct_candidates", 0)
    queue = run / "managed-queue"
    pending = sum((path / "request.json").is_file() and not any((path / n).exists() for n in
                  ("result.json", "infrastructure-error.json", "cancel")) for path in queue.glob("*"))
    failed = len(list(queue.glob("*/infrastructure-error.json")))
    measured = [row for row in finals if row.get("cases_total") and row.get("cases_passed") is not None]
    n = len(finals)
    started = len(list(episodes.glob("*/session.json")))
    passed = sum(row["cases_passed"] == row["cases_total"] for row in measured)
    metrics = {"started_episodes": started, "finalized_episodes": n, "device_measured_episodes": len(measured),
               "pending_judgments": pending, "infrastructure_failures": failed,
               "distinct_candidates": candidates, "skill_invocations": skills,
               # These include failed sessions: a missing final is not proof of active inference.
               "unfinalized_episodes": sum(not (p.parent / "final.json").exists() for p in episodes.glob("*/session.json")),
               "all_cases_passed_episodes": passed}
    judgments = [json.loads(path.read_text()) for path in episodes.glob("*/feedback-*.json")]
    judgments = [row for row in judgments if row.get("cached") is False]
    metrics["candidate_judgments"] = len(judgments)
    compiled = [row for row in judgments if type(row.get("compile_ok")) is bool]
    tested = [row for row in judgments if row.get("cases_total") and row.get("cases_passed") is not None]
    metrics["candidate_compile_measured"] = len(compiled)
    metrics["candidate_device_measured"] = len(tested)
    if judgments:
        metrics["candidate_reward_mean"] = sum(row["score"] for row in judgments)/len(judgments)
    if compiled:
        metrics["candidate_compile_rate"] = sum(row["compile_ok"] for row in compiled)/len(compiled)
    if tested:
        metrics["candidate_case_pass_rate"] = sum(row["cases_passed"]/row["cases_total"] for row in tested)/len(tested)
    if n:
        metrics.update(reward_mean=sum(row["reward"] for row in finals)/n,
                       truncation_rate=sum(row.get("truncated", False) for row in finals)/n,
                       token_limit_rate=reasons.get("token_limit", 0)/n,
                       all_cases_passed_rate=passed/n,
                       compile_rate=sum(row.get("compile_ok", False) for row in finals)/n)
    if measured:
        # Legacy metric: its denominator is device-measured episodes, not all finalized episodes.
        metrics["all_cases_passed"] = passed/len(measured)
        metrics["case_pass_rate"] = sum(row["cases_passed"]/row["cases_total"] for row in measured)/len(measured)
    return {"metrics": metrics, "termination_counts": reasons, "updated_at": time.time()}


def write_tensorboard(writer, metrics):
    for key, number in metrics.items():
        candidate = key.startswith("candidate_")
        axis = metrics["candidate_judgments"] if candidate else metrics["finalized_episodes"]
        writer.add_scalar(("live_candidates/" if candidate else "live/")+key, number, axis)
    writer.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--tensorboard", action="store_true")
    args = parser.parse_args()
    writer = None
    if args.tensorboard:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(str(args.run / "tensorboard/live_episodes"))
    previous = None
    try:
        while True:
            value = snapshot(args.run)
            target = args.run / "live-metrics.json"
            temporary = target.with_suffix(".new")
            temporary.write_text(json.dumps(value, indent=2)); temporary.replace(target)
            if writer and value["metrics"] != previous:
                write_tensorboard(writer, value["metrics"])
            previous = value["metrics"]
            if not args.watch:
                print(json.dumps(value)); return
            time.sleep(15)
    finally:
        if writer:
            writer.close()


if __name__ == "__main__":
    main()
