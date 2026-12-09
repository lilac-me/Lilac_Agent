"""Monitor a submitted Ray job and keep its metrics/checkpoint helpers on the worker."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def monitor(config):
    from ray.job_submission import JobSubmissionClient
    from uni_agent.ascendc.telemetry import snapshot, write_tensorboard
    from torch.utils.tensorboard import SummaryWriter

    run, job = Path(config["run_dir"]), config["job_id"]
    directory = run / "deployment" / job
    lock = (directory / "monitor.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    logs = run / "logs"; logs.mkdir(exist_ok=True)
    uploader = None
    uploader_command = [sys.executable, "-u", "-m", "uni_agent.ascendc.checkpoints", str(run),
                        os.getenv("UNI_AGENT_PERSIST_CHECKPOINT_DIR", config["checkpoint_dir"]),
                        job, "--steps", str(config["training"]["steps"])]
    client = JobSubmissionClient(config["resources"]["ray_address"])
    previous = None
    with lock, SummaryWriter(str(run / "tensorboard/live_episodes")) as writer, (logs / ("watch-"+job+".log")).open("a") as log, (directory / "checkpoints.log").open("a") as upload_log:
        while True:
            if os.getenv("RH2_CHECKPOINT_HDFS") and (uploader is None or uploader.poll() is not None):
                state = run / "checkpoint-persistence" / job / "status.json"
                done = state.exists() and json.loads(state.read_text()).get("phase") in {"complete", "training_ended"}
                if not done:
                    uploader = subprocess.Popen(uploader_command, stdin=subprocess.DEVNULL, stdout=upload_log,
                                                stderr=upload_log, start_new_session=True)
            try:
                status = str(client.get_job_status(job))
                log.write(str(time.time())+" "+json.dumps({"status": status})+"\n"); log.flush()
                value = snapshot(run)
                if value["metrics"] != previous:
                    write_tensorboard(writer, value["metrics"])
                    previous = value["metrics"]
                value.update(job=job, status=status, checkpoint_persistence_enabled=bool(os.getenv("RH2_CHECKPOINT_HDFS")))
                temporary = run / "live-metrics.new"
                temporary.write_text(json.dumps(value, indent=2)); temporary.replace(run / "live-metrics.json")
                if status not in {"PENDING", "RUNNING"}:
                    # The independent uploader rescans final checkpoints before ending.
                    if uploader is None or uploader.poll() is not None:
                        return
            except Exception as error:
                log.write(str(time.time())+" "+json.dumps({"monitor_retry": type(error).__name__})+"\n"); log.flush()
            time.sleep(30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    monitor(json.loads(args.config.read_text()))
