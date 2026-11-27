"""Copy one qualification artifact using authenticated Merlin job execution."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time

ROOT = "/tmp/uni-polar-qualification"

def run_in_pod(command, run_id):
    request = {"job_run_id":run_id,"backend":"auto","exec":command,"exec_timeout_seconds":55}
    proc = subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "platform_cli.py"),
                           "--merlin","job","execute-script","--json",
                           json.dumps(request)], text=True,capture_output=True,timeout=100)
    if proc.returncode or "POLAR_FILE_OK" not in proc.stdout:
        raise RuntimeError(f"Merlin transfer did not acknowledge the operation (exit {proc.returncode})")

def upload(file, run_id):
    if not re.fullmatch(r"[A-Za-z0-9_.-]+",file.name):
        raise ValueError("Invalid file name")
    payload = file.read_bytes()
    sha = hashlib.sha256(payload).hexdigest()
    parts = f"{ROOT}/transfer-{sha}"
    run_in_pod(f"umask 077 && mkdir -p {parts} && echo POLAR_FILE_OK", run_id)
    def send(chunk):
        number, block = chunk
        part = f"{parts}/{number:05d}"
        expected = hashlib.sha256(block).hexdigest()
        encoded = base64.b64encode(block).decode()
        cmd = (f"umask 077 && printf %s {shlex.quote(encoded)} | base64 -d > {part}.new && "
               f"echo '{expected}  {part}.new' | sha256sum -c --status && "
               f"mv {part}.new {part} && echo POLAR_FILE_OK")
        for attempt in range(3):
            try:
                run_in_pod(cmd, run_id)
                return
            except (RuntimeError, subprocess.TimeoutExpired):
                if attempt==2:
                    raise
                time.sleep(attempt+1)
    with ThreadPoolExecutor(max_workers=3) as threads:
        list(threads.map(send, enumerate(payload[i:i+12288] for i in range(0,len(payload),12288))))
    dest = f"{ROOT}/{file.name}"
    run_in_pod(f"umask 077 && cat {parts}/[0-9][0-9][0-9][0-9][0-9] > {dest}.new && "
               f"echo '{sha}  {dest}.new' | sha256sum -c --status && mv {dest}.new {dest} && echo POLAR_FILE_OK", run_id)
    print(f"{file.name} {sha} {len(payload)} bytes verified in the dedicated pod", flush=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("file", type=Path)
    parser.add_argument("--run", required=True)
    args = parser.parse_args()
    upload(args.file, args.run)
