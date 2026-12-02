"""Export per-step operator results from lightweight run records, without reading model tensors."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import re


def load_training_rewards(run: Path) -> dict[int, float]:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    events = EventAccumulator(str(run / "tensorboard"), size_guidance={"scalars": 0})
    events.Reload()
    tag = "critic/rewards/mean"
    if tag not in events.Tags().get("scalars", []):
        return {}
    return {event.step: float(event.value) for event in events.Scalars(tag)}


def summarize(run: Path, rewards: dict[int, float]) -> dict:
    episodes = run / "managed-episodes"
    if not episodes.is_dir():
        raise ValueError("No managed-episodes directory; select an AscendC training run")
    sessions, finals = {}, {}
    for path in sorted(episodes.glob("*/session.json")):
        session = json.loads(path.read_text())
        key = session["session_id"]
        if key in sessions:
            raise ValueError("Duplicate session_id in episode records: " + key)
        sessions[key] = session
        final_path = path.parent / "final.json"
        if final_path.exists():
            final = json.loads(final_path.read_text())
            if final["session_id"] != key:
                raise ValueError("Final judgment belongs to another session: " + key)
            finals[key] = final

    def counts(keys):
        records = [finals[key] for key in keys if key in finals]
        measured = [x for x in records if x.get("cases_total") and x.get("cases_passed") is not None]
        passed = sum(x["cases_passed"] == x["cases_total"] for x in measured)
        return {
            "started": len(keys), "finalized": len(records), "without_final": len(keys) - len(records),
            "device_measured": len(measured), "all_cases_passed": passed,
            "pass_rate_finalized": passed / len(records) if records else None,
            "pass_rate_started": passed / len(keys) if keys else None,
            "token_limit": sum(x.get("stop_reason") == "token_limit" for x in records),
            "operators": sorted({sessions[key]["op_name"] for key in keys}),
        }

    steps, assigned = {}, set()
    for directory in sorted((run / "logs/agents").glob("step_*")):
        match = re.fullmatch(r"step_([0-9]+)", directory.name)
        if not match or not directory.is_dir():
            continue
        keys = {path.name for path in directory.iterdir() if path.is_dir() and path.name in sessions}
        if keys & assigned:
            raise ValueError("A session appears under multiple optimizer steps")
        assigned.update(keys)
        steps[int(match[1])] = counts(keys)
    rows = [{"step": step, "reward": rewards.get(step), **steps.get(step, counts(set()))}
            for step in sorted(set(steps) | set(rewards))]
    return {
        "schema_version": 1, "run_name": run.name,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "summary": counts(set(sessions)), "steps": rows,
        "termination_counts": dict(Counter(x.get("stop_reason", "unknown") for x in finals.values())),
        "unassigned_sessions": len(set(sessions) - assigned),
        "infrastructure_error_records": len(list((run / "managed-queue").glob("*/infrastructure-error.json"))),
        "sources": ["managed-episodes/*/{session,final}.json", "logs/agents/step_*/*", "tensorboard/critic/rewards/mean"],
    }


def markdown(report: dict) -> str:
    total = report["summary"]
    rows = ["# AscendC 训练结果", "", f"Run: `{report['run_name']}`", "",
            f"实际采样 {len(total['operators'])} 种算子，启动 {total['started']} 条轨迹，"
            f"{total['finalized']} 条完成终判，{total['all_cases_passed']} 条全用例通过。", "",
            "| Step | 训练 reward | 完成 / 启动 | 全用例通过 | 通过率（完成轨迹） | 无终判 | token 截断 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in report["steps"]:
        reward = "—" if row["reward"] is None else f"{row['reward']:.6f}"
        rate = "—" if row["pass_rate_finalized"] is None else f"{row['pass_rate_finalized']:.1%}"
        rows.append(f"| {row['step']} | {reward} | {row['finalized']}/{row['started']} | "
                    f"{row['all_cases_passed']} | {rate} | {row['without_final']} | {row['token_limit']} |")
    rows += ["", "通过率分母包含有终判的编译失败；缺失设备计数不伪装成已执行的失败用例。"
             "无终判可能是尚在执行、基础设施错误或任务中断，不能当作活跃推理数。并行 padding 不计入轨迹。",
             "", "reward 来自训练器原始事件；通过数来自独立最终判题。不同步采样算子不同，"
             "曲线不能代替同任务、同初始权重和相同 seeds 的对照评估。",
             "", f"未关联训练步的 session：{report['unassigned_sessions']}；"
             f"判题队列基础设施错误记录：{report['infrastructure_error_records']}。", "", "## 每步算子", ""]
    rows += [f"- Step {row['step']}: " + ", ".join(row["operators"]) for row in report["steps"]]
    return "\n".join(rows) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="Directory for metrics.json and results.md")
    args = parser.parse_args()
    report = summarize(args.run, load_training_rewards(args.run))
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    (args.output / "results.md").write_text(markdown(report))
    print(json.dumps({"output": str(args.output), "summary": report["summary"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
