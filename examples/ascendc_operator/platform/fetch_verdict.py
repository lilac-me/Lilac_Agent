"""Read native result files from the independently scheduled qualification job."""
import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tarfile
import time


files = ("metrics.json", "verify_report.json", "performance.json", "qualification.json", "metrics_error.log")
script = """from pathlib import Path
import io, tarfile, hashlib, json, base64, sys, os
from operator_reward import candidate_reward_from_metrics, is_infra_failure
d=Path(sys.argv[1])
metrics=json.loads((d/'metrics.json').read_text())
record={'candidate_sha256':metrics['evaluated_candidate_sha256'],'seed':int(sys.argv[2]),'task_sha256':os.environ['UNI_AGENT_TASK_SHA256'],'metrics':metrics,
        'infrastructure_failure':is_infra_failure(metrics),'ladder_reward':candidate_reward_from_metrics(metrics,'correctness_banded')}
if d.name == 'judge_out':
    saved=json.loads((d/'qualification.json').read_text())
    if saved != record:
        raise ValueError('Persisted independent job report differs from its native metrics or seed')
s=io.BytesIO()
with tarfile.open(fileobj=s,mode='w:gz') as archive:
    for n in sys.argv[3:]:
        if n=='qualification.json':
            data=json.dumps(record,ensure_ascii=False,indent=2).encode()
        elif (d/n).is_file():
            data=(d/n).read_bytes()
        else:
            continue
        info=tarfile.TarInfo(n);info.size=len(data);archive.addfile(info,io.BytesIO(data))
v=s.getvalue()
print('POLAR_ARTIFACT',hashlib.sha256(v).hexdigest(),base64.b64encode(v).decode())
"""
def fetch_archive(request):
    """Retry only the read of this same immutable result; never resubmit a judge."""
    command = [sys.executable, str(Path(__file__).resolve().parent / "platform_cli.py"),
               "--merlin", "job", "execute-script", "--json", json.dumps(request)]
    failures = []
    for attempt in range(3):
        try:
            res = subprocess.run(command, capture_output=True, text=True, timeout=30)
        except subprocess.TimeoutExpired:
            failures.append({"kind": "transport_timeout"})
        else:
            if res.returncode == 0:
                lines = [s for s in res.stdout.splitlines() if s.startswith("POLAR_ARTIFACT ")]
                if len(lines) == 1:
                    _, sha, payload = lines[0].split()
                    raw = base64.b64decode(payload, validate=True)
                    if hashlib.sha256(raw).hexdigest() != sha:
                        raise ValueError("Native artifact checksum mismatch")
                    return raw, failures
                failures.append({"kind": "missing_export_marker"})
            else:
                # Do not print access links, command bodies, or authentication data.
                failures.append({"kind": "remote_read_failed", "exit_code": res.returncode,
                                 "stdout_sha256": hashlib.sha256(res.stdout.encode()).hexdigest(),
                                 "stderr_sha256": hashlib.sha256(res.stderr.encode()).hexdigest()})
        if attempt < 2:
            time.sleep(2 * (attempt + 1))
    raise RuntimeError("Native result read failed after three reads of the same job: " + json.dumps(failures))


def unpack_archive(raw, destination):
    contents = {}
    with tarfile.open(fileobj=io.BytesIO(raw)) as archive:
        for member in archive:
            if not member.isfile() or member.name not in files or member.name in contents:
                raise ValueError("Unexpected native result archive member")
            contents[member.name] = archive.extractfile(member).read()
    if not {"metrics.json", "qualification.json"}.issubset(contents):
        raise ValueError("Incomplete native result archive")
    summary = json.loads(contents["qualification.json"])
    if summary["metrics"] != json.loads(contents["metrics.json"]):
        raise ValueError("Native result metrics differ from qualification")
    destination.mkdir(parents=True, exist_ok=True)
    for name, data in contents.items():
        temporary = destination / (name + ".new")
        temporary.write_bytes(data)
        temporary.replace(destination / name)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["revision-1-report", "judge_out"])
    parser.add_argument("destination", type=Path)
    parser.add_argument("--run", required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    cmd = "cd /tmp/uni-polar-qualification && python3 -c " + shlex.quote(script) + " " + args.phase + " " + str(args.seed) + " " + " ".join(files)
    # Three bounded attempts fit inside execute()'s existing 120-second child timeout.
    req = {"job_run_id": args.run, "backend": "auto", "exec": cmd, "exec_timeout_seconds": 20}
    raw, retries = fetch_archive(req)
    summary = unpack_archive(raw, args.destination)
    if retries:
        (args.destination / "read-retries.json").write_text(json.dumps(retries))
    print(args.phase, summary["metrics"]["error_type"], summary["ladder_reward"], summary["candidate_sha256"])


if __name__ == "__main__":
    main()
