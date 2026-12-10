"""Cluster-side controller supervisor; survives the SSH client disconnecting."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def supervise(run):
    run = run.resolve()
    state = run / "controller"
    state.mkdir(exist_ok=True)
    (run / "managed-queue").mkdir(exist_ok=True)
    lock = (state / "supervisor.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    env = dict(os.environ, UNI_AGENT_T2A_RUN=str(run))
    command = [sys.executable, "-u", str(Path(__file__).with_name("serve_queue.py")),
               str(state / "jobs"), str(state / "stop"), "--judge-cards", "1"]
    site_path = os.environ.get("UNI_AGENT_PLATFORM_CONFIG")
    if site_path and json.loads(Path(site_path).read_text()).get("resident_pool"):
        command = [sys.executable, "-u", "-m", "examples.cuda_operator.resident_pool",
                   str(state / "jobs"), str(state / "stop")]
    restarts = 0
    with lock, (state / "controller.log").open("a") as log:
        while not (state / "stop").exists():
            child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=log, env=env)
            (state / "supervisor.json").write_text(json.dumps({"pid": os.getpid(), "child_pid": child.pid,
                "restarts": restarts, "started": time.time(), "run": str(run)}))
            child.wait()
            if child.returncode == 0:
                return
            restarts += 1
            if not (state / "stop").exists():
                time.sleep(min(30, 2*restarts))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["start", "run", "status", "stop"])
    cli.add_argument("directory", type=Path)
    args = cli.parse_args()
    run = args.directory.resolve()
    state = run / "controller"
    if args.action == "run":
        supervise(run)
    elif args.action == "start":
        if (state / "stop").exists():
            raise ValueError("This controller was explicitly stopped; archive its stop marker before resuming")
        state.mkdir(exist_ok=True)
        with (state / "supervisor.log").open("a") as log:
            process = subprocess.Popen([sys.executable, "-u", __file__, "run", str(run)],
                                       stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
        time.sleep(.5)
        if process.poll() is not None:
            raise RuntimeError("Supervisor did not acquire ownership; inspect supervisor.log")
        print(json.dumps({"supervisor_pid": process.pid, "state": str(state)}))
    elif args.action == "stop":
        (state / "stop").touch()  # Drain admitted requests; do not terminate arbitrary platform jobs.
    else:
        value = json.loads((state / "supervisor.json").read_text())
        heartbeat = run / "managed-queue/controller-heartbeat"
        value["heartbeat_age_seconds"] = time.time()-float(heartbeat.read_text()) if heartbeat.exists() else None
        print(json.dumps(value))


if __name__ == "__main__":
    main()
