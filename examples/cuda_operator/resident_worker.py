"""Authenticated SSH RPC for one resident GPU slot; generated code runs only in bwrap."""
from __future__ import annotations

import argparse
import base64
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import tempfile
import time

try:
    from . import resident_sandbox
except ImportError:  # Standalone deployment beside the immutable runtime archive.
    import resident_sandbox

FILES = {"qualification.json", "metrics.json", "verify_report.json", "performance.json", "metrics_error.log"}


def save(path, value):
    path = Path(path)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        json.dump(value, stream, ensure_ascii=False)
        name = stream.name
    os.replace(name, path)


def validate(request):
    for key, pattern in (("uid", r"[a-f0-9]{32}"), ("candidate_sha256", r"[a-f0-9]{64}"),
                         ("task_sha256", r"[a-f0-9]{64}"), ("support_sha256", r"[a-f0-9]{64}"),
                         ("op_name", r"[A-Za-z_][A-Za-z0-9_]*")):
        if not re.fullmatch(pattern, request.get(key, "")):
            raise ValueError("Invalid request " + key)
    if type(request.get("seed")) is not int or not 0 <= request["seed"] < 2**31:
        raise ValueError("Invalid workload seed")
    if request.get("phase") not in ("candidate", "final"):
        raise ValueError("Invalid judge phase")


def alive(pid):
    try:
        os.kill(int(pid), 0)
        status = Path('/proc') / str(int(pid)) / 'status'
        if any(line.startswith('State:') and 'Z (zombie)' in line for line in status.read_text().splitlines()):
            return False
        return True
    except (OSError, TypeError, ValueError):
        return False


def read_outputs(workspace):
    """Only bounded regular files cross out of the generated-code namespace."""
    directory = workspace / "judge_out"
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError("Missing or linked verdict directory")
    files = {}
    for name in FILES:
        path = directory / name
        if not path.exists():
            continue
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_size > 256_000:
                raise ValueError("Invalid verdict file")
            raw = stream.read()
        if name == "metrics_error.log" and len(raw) > 18000:
            raw = raw[-18000:]
        files[name] = raw.decode(errors="replace")
    if "qualification.json" not in files:
        raise ValueError("No complete qualification verdict")
    return files


def run_request(root, uid):
    folder = root / "requests" / uid
    request = json.loads((folder / "request.json").read_text())
    validate(request)
    lock = (root / "execution.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX)
    started = time.time()
    state = {"uid": uid, "pid": os.getpid(), "phase": "running", "started_at": started}
    def beat():
        save(folder / "status.json", {**state, "heartbeat_at": time.time()})
    # The submitter publishes this process ID before releasing admission.lock.
    with (root / "admission.lock").open("a") as admission:
        fcntl.flock(admission, fcntl.LOCK_EX)
        save(root / "active.json", state)
    beat()
    try:
        expected = json.loads((root / "worker.json").read_text())
        if request["support_sha256"] != expected["support_sha256"]:
            raise ValueError("Different immutable runtime requested")
        raw = (folder / "candidate.tar.gz").read_bytes()
        if hashlib.sha256(raw).hexdigest() != request["candidate_sha256"]:
            raise ValueError("Candidate changed after admission")
        with tempfile.TemporaryDirectory(prefix=uid + "-", dir=root / "sandboxes") as temporary:
            workspace = Path(temporary)
            (workspace / (request["op_name"] + "_impl.tar.gz")).write_bytes(raw)
            (workspace / "home").mkdir()
            env = {"UNI_AGENT_WORKLOAD_SEED": str(request["seed"]), "UNI_AGENT_OP_NAME": request["op_name"],
                   "UNI_AGENT_TASK_SHA256": request["task_sha256"],
                   "POLAR_CANDIDATE_SHA256": request["candidate_sha256"],
                   "POLAR_EXPECTED_DEVICE": expected["device"]}
            with (folder / "sandbox.log").open("w") as log:
                execution = resident_sandbox.run(workspace, root / "runtime", env, log,
                    cancelled=lambda: (folder / "cancel").exists(), heartbeat=beat)
            if execution["returncode"] or execution["reason"]:
                raise RuntimeError("Sandbox ended without a verdict: " + json.dumps(execution))
            files = read_outputs(workspace)
            verdict = json.loads(files["qualification.json"])
            if any(verdict.get(key) != request[key] for key in ("candidate_sha256", "task_sha256", "seed")):
                raise ValueError("Sandbox verdict belongs to another request")
            result = {"uid": uid, "files": files, "execution": execution,
                      "isolation": "bubblewrap-user-net-ipc-mount+dedicated-pod-pid+uid-reap",
                      "slot": expected["slot"], "pool_job_id": expected["job_id"],
                      "support_sha256": expected["support_sha256"]}
        # The fresh workspace and all namespace processes are gone before publishing.
        result["cleaned"] = True
        save(folder / "result.json", result)
        state.update(phase="complete", finished_at=time.time(), elapsed_seconds=time.time()-started)
    except Exception as error:
        state.update(phase="failed", reason=str(error)[:1600], finished_at=time.time())
    finally:
        save(folder / "status.json", state)
        save(root / "active.json", state)
        lock.close()


def rpc(root, body):
    config = json.loads((root / "worker.json").read_text())
    action = body.get("action")
    if action == "health":
        active = root / "active.json"
        return {"config": config, "active": json.loads(active.read_text()) if active.exists() else None}
    request = body["request"]
    validate(request)
    folder = root / "requests" / request["uid"]
    if request["support_sha256"] != config["support_sha256"]:
        raise ValueError("Runtime identity differs")
    with (root / "admission.lock").open("a") as admission:
        fcntl.flock(admission, fcntl.LOCK_EX)
        if folder.exists():
            if json.loads((folder / "request.json").read_text()) != request:
                raise ValueError("Request ID was reused for different input")
        elif action == "submit":
            active_path = root / "active.json"
            active = json.loads(active_path.read_text()) if active_path.exists() else {}
            if active.get("phase") in ("accepted", "running") and alive(active.get("pid")):
                return {"busy": True, "uid": active["uid"]}
            raw = base64.b64decode(body["archive"], validate=True)
            if len(raw) > 2_000_000 or hashlib.sha256(raw).hexdigest() != request["candidate_sha256"]:
                raise ValueError("Invalid source archive")
            folder.mkdir()
            save(folder / "request.json", request)
            (folder / "candidate.tar.gz").write_bytes(raw)
            with (folder / "worker.log").open("a") as log:
                child = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "run", str(root), request["uid"]],
                    stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
            active = {"uid": request["uid"], "pid": child.pid, "phase": "accepted", "accepted_at": time.time()}
            save(folder / "status.json", active)
            save(root / "active.json", active)
        else:
            return {"missing": True}
        if action == "cancel":
            (folder / "cancel").touch()
        status = json.loads((folder / "status.json").read_text())
        if status["phase"] in ("accepted", "running") and not alive(status.get("pid")):
            status.update(phase="failed", reason="Resident worker exited before publishing a complete verdict")
            save(folder / "status.json", status)
        if status["phase"] == "complete":
            return {"status": status, "result": json.loads((folder / "result.json").read_text())}
        return {"status": status}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("rpc", "run"))
    parser.add_argument("root", type=Path)
    parser.add_argument("uid", nargs="?")
    args = parser.parse_args()
    root = args.root.resolve()
    if args.action == "run":
        if not re.fullmatch(r"[a-f0-9]{32}", args.uid or ""):
            parser.error("Invalid request ID")
        run_request(root, args.uid)
    else:
        raw = sys.stdin.buffer.read(3_000_001)
        if len(raw) > 3_000_000:
            raise ValueError("Oversized RPC")
        print(json.dumps(rpc(root, json.loads(raw)), ensure_ascii=False))


if __name__ == "__main__":
    main()
