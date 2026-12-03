"""Submit traceable native plumbing checks and collect verified deployment acceptance."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
from uuid import uuid4

from uni_agent.ascendc.project import bind_project, current_project
from uni_agent.tasks.ascendc.managed import managed_judge_result
from examples.ascendc_operator.managed_project import pack


def submit(run, operator, source, seed, kind):
    if type(seed) is not int or not 0 <= seed < 2**31:
        raise ValueError("Invalid workload seed")
    manifest = json.loads((run / "dataset-manifest.json").read_text())
    entries = [entry for entry in manifest["tasks"].values() if entry["op_name"] == operator]
    if len(entries) != 1:
        raise ValueError("Select one prepared operator")
    task = json.loads((run / entries[0]["stage"]).parent.joinpath("task.json").read_text())
    meta = {key: task[key] for key in ("task_id", "task_sha256", "op_name", "cases_total")}
    project = bind_project(run, meta)
    uid = uuid4().hex
    work = run / "acceptance-fixtures" / uid
    work.mkdir(parents=True)
    shutil.copytree(project.stage / operator, work / operator)
    for name in project.editable:
        path = source / name
        if path.is_file():
            (work / name).write_bytes(path.read_bytes())
    if not all((source / name).is_file() for name in (project.host, project.device)):
        raise ValueError("Source project must include both host and device implementations")
    candidate = work / project.archive
    token = current_project.set(project)
    try:
        pack(work, project.stage, candidate)
    finally:
        current_project.reset(token)
    request = {**project.metadata, "seed": seed, "phase": "final", "candidate_sha256": hashlib.sha256(candidate.read_bytes()).hexdigest()}
    queue = run / "managed-queue"; queue.mkdir(exist_ok=True)
    pending = queue / (".pending-"+uid); pending.mkdir()
    shutil.copyfile(candidate, pending / project.archive)
    (pending / "request.json").write_text(json.dumps(request)); pending.rename(queue / uid)
    receipt = {"request_id": uid, **request, "source_kind": kind}
    (work / "acceptance-request.json").write_text(json.dumps(receipt, indent=2))
    return receipt


def collect(run, receipts):
    results = []
    for receipt in receipts:
        queue = run / "managed-queue" / receipt["request_id"]
        if (queue / "infrastructure-error.json").exists():
            raise RuntimeError("Acceptance encountered a judge infrastructure error: " + receipt["request_id"])
        if not (queue / "result.json").exists():
            raise RuntimeError("Native judgment is still pending: " + receipt["request_id"])
        record = json.loads((queue / "result.json").read_text())
        request = json.loads((queue / "request.json").read_text())
        project = bind_project(run, request)
        archive = queue / project.archive
        sha = hashlib.sha256(archive.read_bytes()).hexdigest()
        if sha != request["candidate_sha256"] or any(request.get(key) != receipt.get(key) for key in
                ("candidate_sha256", "task_sha256", "task_id", "op_name", "seed", "cases_total")):
            raise ValueError("Acceptance request identity has changed")
        result = managed_judge_result(record, job_id=record["job_id"], candidate_sha256=sha, seed=request["seed"],
                                      expected_cases=project.cases_total, task_sha256=project.task_sha256, **project.judge_identity)
        if (not result.reward > 0 or result.extra_info.get("cases_total") != project.cases_total
                or not isinstance(record.get("case_oks"), list)):
            raise ValueError("Acceptance needs a real device reward and complete workload coverage")
        results.append({**receipt, "job_id": record["job_id"], "reward": result.reward,
                        "cases_passed": result.extra_info["cases_passed"], "cases_total": project.cases_total})
    if not results:
        raise ValueError("No native acceptance requests")
    report = {"dataset_manifest_sha256": hashlib.sha256((run / "dataset-manifest.json").read_bytes()).hexdigest(),
              "reward_signal_verified": True, "mode": "native_execution_plumbing", "results": results,
              "qualified_task_sha256": sorted({row["task_sha256"] for row in results})}
    temporary = run / "acceptance.new"
    temporary.write_text(json.dumps(report, indent=2)); temporary.replace(run / "acceptance.json")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["submit", "collect"])
    parser.add_argument("run", type=Path)
    parser.add_argument("--operator")
    parser.add_argument("--source-project", type=Path)
    parser.add_argument("--seed", type=int, default=22000)
    parser.add_argument("--source-kind", choices=["previous_policy", "plumbing_fixture"])
    parser.add_argument("--receipts", type=Path, help="JSON array of submitted acceptance receipts")
    args = parser.parse_args()
    if args.action == "submit":
        if not args.operator or not args.source_project or not args.source_kind:
            parser.error("submit requires --operator, --source-project, --source-kind")
        result = submit(args.run.resolve(), args.operator, args.source_project, args.seed, args.source_kind)
    else:
        receipts = json.loads(args.receipts.read_text()) if args.receipts else [json.loads(path.read_text())
                   for path in sorted((args.run / "acceptance-fixtures").glob("*/acceptance-request.json"))]
        result = collect(args.run.resolve(), receipts)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
