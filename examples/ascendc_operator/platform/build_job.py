"""Construct bounded, top-level Polar judge jobs from a reviewed site template."""
import hashlib
import io
import json
import os
from pathlib import Path
import re
import tarfile
from uni_agent.ascendc.devices import CUDA_JUDGE_DEVICES


HERE = Path(__file__).resolve().parent


def settings():
    config = json.loads(Path(os.environ["UNI_AGENT_PLATFORM_CONFIG"]).read_text())
    if config["idc"] not in {"hl", "yg"} or config["max_cards"] not in {1, 2, 4}:
        raise ValueError("Unreviewed judge placement or device budget")
    if type(config["bu_id"]) is not int or type(config["bl_id"]) is not int:
        raise ValueError("Explicit authorized resource ownership is required")
    if Path(config["support_archive"]).name != "support.tar.xz":
        raise ValueError("The immutable runtime archive must be named support.tar.xz")
    backend = config.get("operator_backend", "ascendc")
    if backend not in {"ascendc", "cuda_cpp"}:
        raise ValueError("Unknown site judge backend")
    if backend == "cuda_cpp" and config.get("expected_device") not in CUDA_JUDGE_DEVICES:
        raise ValueError("CUDA judge requires an explicit L20 or H20 target")
    return config


def validate_candidate(raw, project):
    """Only host/device source may differ from the frozen task skeleton/reference."""
    expected = {}
    for path in (project.stage / project.op_name).rglob("*"):
        if path.is_file() and not path.is_symlink():
            expected[path.relative_to(project.stage).as_posix()] = path.read_bytes()
    expected["__polar_reference/model.py"] = (project.stage / "input" / (project.op_name + ".py")).read_bytes()
    expected["__polar_reference/cases.json"] = (project.stage / "input" / (project.op_name + ".json")).read_bytes()
    seen = set()
    with tarfile.open(fileobj=io.BytesIO(raw)) as archive:
        for member in archive:
            if not member.isfile() or member.name not in expected or member.name in seen or member.size > 1000000:
                raise ValueError("Unexpected, duplicate, linked or oversized candidate archive member")
            seen.add(member.name)
            content = archive.extractfile(member).read()
            if member.name not in project.editable and content != expected[member.name]:
                raise ValueError("Candidate modified the immutable harness or reference")
    if seen != set(expected):
        raise ValueError("Candidate is missing a project/reference file")


def job(name, seed, gpu_count, candidate, project):
    config = settings()
    if config.get("operator_backend", "ascendc") != project.backend:
        raise ValueError("Site judge backend differs from the prepared task")
    if project.backend == "cuda_cpp" and (gpu_count != 1 or config["expected_device"] != project.judge_device):
        raise ValueError("CUDA judges require one matching L20/H20 per isolated task")
    if re.fullmatch(r"uni-polar-[a-z0-9-]{1,48}", name) is None:
        raise ValueError("Invalid dedicated job name")
    if gpu_count not in (1, 2, 4) or gpu_count > config["max_cards"] or not 0 <= seed < 2**31:
        raise ValueError("Invalid workload seed or device request")
    raw = candidate.read_bytes()
    if len(raw) > 2000000:
        raise ValueError("Source package exceeds task size limit")
    validate_candidate(raw, project)
    job_spec = json.loads(Path(config["job_template"]).read_text())
    conf = job_spec["CustomJob"]
    if (conf["BuId"], conf["BlId"]) != (config["bu_id"], config["bl_id"]):
        raise ValueError("Template ownership differs from the authorized resource scope")
    conf["ResourceParam"]["Idc"] = [config["idc"]]
    conf["Name"] = name
    roles = conf["ResourceParam"]["Roles"]
    if len(roles) != 1 or len(roles[0]["Resource"]) != 1:
        raise ValueError("Judge template must allocate exactly one role and resource group")
    if project.backend == "cuda_cpp":
        # Keep the reviewed GPU template's CPU/RAM sizing; runtime checks exact GPU identity.
        roles[0]["Resource"][0].update(Gpu=gpu_count)
    else:
        roles[0]["Resource"][0].update(Gpu=gpu_count, Cpu=10*gpu_count, Memory=179200*gpu_count)
    support = Path(config["support_archive"])
    if project.backend == "cuda_cpp":
        provenance = json.loads(support.with_suffix(".manifest.json").read_text())
        if (provenance.get("operator_backend") != project.backend or provenance.get("judge_device") != project.judge_device
                or provenance.get("archive_sha256") != hashlib.sha256(support.read_bytes()).hexdigest()):
            raise ValueError("CUDA support archive does not match its backend/device manifest")
    env = {"UNI_AGENT_WORKLOAD_SEED": str(seed), "UNI_AGENT_OP_NAME": project.op_name,
           "UNI_AGENT_TASK_SHA256": project.task_sha256, "POLAR_JOB_CARDS": str(gpu_count),
           "POLAR_SUPPORT_SHA256": hashlib.sha256(support.read_bytes()).hexdigest(),
           "POLAR_CANDIDATE_SHA256": hashlib.sha256(raw).hexdigest()}
    if project.backend == "cuda_cpp":
        env.update(POLAR_OPERATOR_BACKEND=project.backend, POLAR_EXPECTED_DEVICE=project.judge_device)
    lines = ["set -eu", "umask 077", "mkdir -p /tmp/uni-polar-qualification",
             "cd /tmp/uni-polar-qualification", "echo POLAR_JOB_READY",
             "for n in $(seq 1 180); do test -s candidate.sha256 && test -s support.tar.xz && break; sleep 10; done",
             'echo "$POLAR_SUPPORT_SHA256  support.tar.xz" | sha256sum -c -',
             'test "$POLAR_CANDIDATE_SHA256" = "$(cat candidate.sha256)"',
             "tar xJf support.tar.xz", "exec timeout 1500 bash qualification.sh"]
    conf["JobParam"].update(Entrypoint="\n".join(lines), Env=env)
    return job_spec
