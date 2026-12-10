"""Four-slot persistent GPU controller using authenticated SSH and fresh sandboxes."""
from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time


class TransportUnavailable(RuntimeError):
    pass


class Pool:
    def __init__(self, config):
        self.config = config
        self.slots = {str(slot["id"]): slot for slot in config["slots"]}
        if not 1 <= len(self.slots) <= 4 or len(self.slots) != len(config["slots"]):
            raise ValueError("Pool must contain one to four distinct slots")
        if len({x["pod"] for x in self.slots.values()}) != len(self.slots):
            raise ValueError("Each slot must have its own single-GPU platform pod")
        if config["idc"] != "yg" or config["device"] != "NVIDIA L20":
            raise ValueError("This pool is explicitly bound to YG L20")
        if not Path(config["root"]).is_absolute():
            raise ValueError("Absolute pool root required")

    def rpc(self, slot, body):
        node = self.slots[str(slot)]
        command = shlex.join(["python3", self.config["root"] + "/resident_worker.py", "rpc", self.config["root"]])
        ssh = ["ssh", "-T", "-i", self.config["identity"], "-o", "IdentitiesOnly=yes",
               "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
               "-o", "UserKnownHostsFile=" + self.config["known_hosts"], "-o", "ConnectTimeout=8",
               "-p", str(node["port"]), "tiger@" + node["host"], command]
        try:
            response = subprocess.run(ssh, input=json.dumps(body), text=True, capture_output=True, timeout=25)
        except subprocess.TimeoutExpired as error:
            raise TransportUnavailable("Judge SSH response timed out; preserve request") from error
        if response.returncode == 255:
            raise TransportUnavailable("Judge SSH unavailable; preserve request")
        if response.returncode:
            raise RuntimeError("Resident worker rejected request: " + response.stderr[-2000:])
        if len(response.stdout) > 300_000:
            raise ValueError("Oversized resident response")
        return json.loads(response.stdout)

    def health(self):
        for slot in self.slots:
            remote = self.rpc(slot, {"action": "health"})["config"]
            if any(remote.get(key) != self.config[key] for key in ("device", "job_id", "support_sha256")) or str(remote["slot"]) != slot:
                raise ValueError("Resident slot identity differs from the reviewed pool")


def main(root, finish):
    legacy_path = Path(__file__).parents[1] / "ascendc_operator/platform"
    sys.path.insert(0, str(legacy_path))
    from build_job import settings
    from run_managed_judge import save
    from serve_queue import pending, read_request, deliver, deliver_compiler_log, probe_platform_health
    from skill_feedback import skill_feedback
    site = settings()
    pool = Pool(json.loads(Path(site["resident_pool"]).read_text()))
    if (pool.config["bl_id"], pool.config["bu_id"], len(pool.slots)) != (site["bl_id"], site["bu_id"], site["max_cards"]):
        raise ValueError("Pool scope or GPU count differs from the authorized site")
    pool.health()
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / "controller.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def execute(uid, slot):
        work = root / uid
        request = read_request(uid, work)
        payload = {key: request[key] for key in ("candidate_sha256", "task_sha256", "seed", "phase", "op_name")}
        payload.update(uid=uid, support_sha256=pool.config["support_sha256"])
        source = work / (request["op_name"] + "_impl.tar.gz")
        body = {"action": "submit", "request": payload, "archive": base64.b64encode(source.read_bytes()).decode()}
        last_response = time.monotonic()
        while True:
            try:
                reply = pool.rpc(slot, body)
            except TransportUnavailable:
                if time.monotonic() - last_response > 120:
                    raise  # Restart and reattach the original lease; do not invent a verdict.
                time.sleep(3)
                continue
            last_response = time.monotonic()
            if reply.get("busy"):
                raise RuntimeError("Slot has an unrelated active request; refusing to overlap judges")
            if reply.get("missing"):
                raise RuntimeError("Admitted resident request disappeared")
            status = reply["status"]
            if status["phase"] == "failed":
                deliver(uid, "infrastructure-error.json", {"reason": status.get("reason", "Resident judge failed")})
                save(work / "pool-released.json", {"slot": slot, "uid": uid, "job_id": pool.config["job_id"], "failed": True})
                return
            if status["phase"] == "complete":
                evidence = reply["result"]
                if evidence.get("cleaned") is not True or evidence["uid"] != uid or str(evidence["slot"]) != slot:
                    raise ValueError("Resident verdict lacks cleanup or request identity")
                if evidence["support_sha256"] != pool.config["support_sha256"] or evidence["pool_job_id"] != pool.config["job_id"]:
                    raise ValueError("Resident verdict belongs to another pool/runtime")
                native = work / "native-results"
                native.mkdir(exist_ok=True)
                allowed = {"qualification.json", "metrics.json", "performance.json", "verify_report.json", "metrics_error.log"}
                if set(evidence["files"]) - allowed:
                    raise ValueError("Unexpected resident result file")
                for name, content in evidence["files"].items():
                    (native / name).write_text(content)
                record = json.loads(evidence["files"]["qualification.json"])
                if any(record.get(key) != payload[key] for key in ("candidate_sha256", "task_sha256", "seed")):
                    raise ValueError("Resident verdict input identity differs")
                if record["infrastructure_failure"] or record["ladder_reward"] is None:
                    deliver(uid, "infrastructure-error.json", {"reason": "Resident judge infrastructure: " + str(record["metrics"].get("error_type"))})
                else:
                    if record["metrics"].get("device_name") != pool.config["device"] or record["metrics"].get("operator_backend") != "cuda_cpp":
                        raise ValueError("Resident judge used a different device/backend")
                    record.update(job_id=pool.config["job_id"], run_id=pool.config["merlin_run"],
                                  executor="resident_gpu_polar", pool_slot=slot,
                                  isolation=evidence["isolation"], execution=evidence["execution"])
                    verification = json.loads(evidence["files"].get("verify_report.json", "{}"))
                    if "case_oks" in verification:
                        record["case_oks"] = verification["case_oks"]
                    record["per_case"] = json.loads(evidence["files"].get("performance.json", "{}" )).get("per_case", [])
                    record["diagnostics"] = evidence["files"].get("metrics_error.log", "")[-6000:]
                    record["polar_skill_feedback"] = skill_feedback(work, record)
                    save(work / "result.json", record)
                    deliver_compiler_log(uid, work, record)
                    deliver(uid, "result.json", record)
                save(work / "pool-released.json", {"slot": slot, "uid": uid, "job_id": pool.config["job_id"], "cleaned": True})
                return
            body = {"action": "cancel" if (work / "cancel").exists() else "status", "request": payload}
            time.sleep(1)

    futures = {}
    last_probe = 0
    ended = False
    with lock, ThreadPoolExecutor(max_workers=len(pool.slots)) as threads:
        while not ended and not finish.exists() or futures:
            for uid in list(futures):
                if futures[uid].done():
                    futures.pop(uid).result()  # Supervisor can reattach the same durable leases.
            waiting = pending()
            if waiting is None:
                ended = True
                waiting = []
                for uid in futures:
                    (root / uid / "cancel").touch()
            if time.monotonic() - last_probe > 60:
                pool.health()
                probe_platform_health()
                last_probe = time.monotonic()
            leases = {}
            for path in root.glob("*/pool-lease.json"):
                if not (path.parent / "pool-released.json").exists():
                    value = json.loads(path.read_text())
                    if value["job_id"] != pool.config["job_id"]:
                        raise ValueError("Unreleased lease belongs to another resident pool")
                    if value["slot"] in leases:
                        raise ValueError("Two unreleased requests claim the same GPU slot")
                    leases[value["slot"]] = path.parent.name
            for slot, uid in leases.items():
                if uid not in futures:
                    futures[uid] = threads.submit(execute, uid, slot)
            for uid, cancelled in waiting:
                work = root / uid
                work.mkdir(exist_ok=True)
                if cancelled:
                    (work / "cancel").touch()
                    if uid not in futures:
                        deliver(uid, "infrastructure-error.json", {"reason": "Training cancelled this judgment"})
                elif uid not in futures and not finish.exists():
                    available = sorted(set(pool.slots) - set(leases))
                    if available:
                        slot = available[0]
                        save(work / "pool-lease.json", {"slot": slot, "uid": uid, "job_id": pool.config["job_id"], "pod": pool.slots[slot]["pod"]})
                        leases[slot] = uid
                        futures[uid] = threads.submit(execute, uid, slot)
            time.sleep(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("finish", type=Path)
    args = parser.parse_args()
    main(args.root, args.finish)
