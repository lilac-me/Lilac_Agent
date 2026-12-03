"""Submit or resume an authenticated, disposable Polar job for one AscendC candidate."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from build_job import HERE, job, settings
from uni_agent.ascendc.project import bind_project
from pod_file import ROOT, run_in_pod, upload


def save(path, value):
    tmp=path.with_suffix(".new")
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n")
    os.replace(tmp,path)


class LocalSessionUnavailable(RuntimeError):
    """The local wrapper returned before sending any request to the bank."""


class JudgeAdmissionPending(RuntimeError):
    """Keep an existing queued allocation until the caller's judgment deadline."""


def bank(*args):
    p=subprocess.run([sys.executable,str(HERE/"platform_cli.py"),"power-pool","job",*args],
                     capture_output=True,text=True,timeout=90)
    d=json.loads(p.stdout)
    if p.returncode == 2 and (d.get("error") or {}).get("code") == "LOCAL_BYTECLOUD_SESSION_UNAVAILABLE":
        warning = Path(os.environ["UNI_AGENT_T2A_RUN"]) / "controller/auth-required.json"
        warning.write_text(json.dumps({"since": time.time(), "action": "renew remote CLI/service-account authorization"}))
        raise LocalSessionUnavailable("Waiting for ByteCloud renewal")
    if p.returncode or d.get("status")!="success":
        raise RuntimeError(f"Power Pool {args[0]} failed: {str((d.get('error') or {}).get('code'))}")
    warning = Path(os.environ["UNI_AGENT_T2A_RUN"]) / "controller/auth-required.json"
    warning.unlink(missing_ok=True)
    return d["data"]


def runtime_diagnostics(path):
    """Return distinct device error descriptions, omitting addresses and register dumps."""
    if not path.is_file():
        return []
    rows=re.findall(r"errorStr:\s*(.+?)(?=\s+fixp_error|$)",path.read_text(errors="replace"),re.M)
    return list(dict.fromkeys(s.strip()[:450] for s in rows if s.strip()))[:4]


def wait_until(run_id, condition, timeout, cancelled):
    deadline=time.monotonic()+timeout
    while time.monotonic()<deadline:
        if cancelled and cancelled.exists():
            raise RuntimeError("Training cancelled this judgment")
        try:
            run_in_pod("test "+condition+" && echo POLAR_FILE_OK", run_id)
            return
        except (RuntimeError,subprocess.TimeoutExpired):
            time.sleep(12)
    raise TimeoutError("No confirmed judge readiness before the platform deadline")


def execute(work, seed, cards, name, existing, cancel):
    request=json.loads((work/"request.json").read_text())
    project=bind_project(Path(os.environ["UNI_AGENT_T2A_RUN"]), request)
    source=work/project.archive
    sha=hashlib.sha256(source.read_bytes()).hexdigest()
    state=work/"platform.json"
    if state.exists():
        old=json.loads(state.read_text())
        if old["sha256"]!=sha or old["seed"]!=seed:
            raise ValueError("Different input for an existing job")
        job_id=old["job_id"]
    elif existing:
        job_id=existing
        save(state,{"job_id":job_id,"sha256":sha,"seed":seed})
    else:
        req=work/"platform-request.json"
        save(req,job(name,seed,cards,source,project))
        # The intent file prevents an automatic second submission after an ambiguous create response.
        marker=work/"creation-started"
        with marker.open("x") as out:
            out.write(name)
        try:
            job_id=bank("create","--from-file",str(req),"--dangerously-skip-confirmation")["JobId"]
        except LocalSessionUnavailable:
            marker.unlink()
            raise
        save(state,{"job_id":job_id,"sha256":sha,"seed":seed})
    print("Dedicated job",job_id,flush=True)
    run_id=None
    # A pending HL allocation can take longer than five minutes before its Merlin run exists.
    deadline=time.monotonic()+3600
    while time.monotonic()<deadline:
        if cancel and cancel.exists():
            raise RuntimeError("Training cancelled this judgment")
        info=bank("get","--job-id",job_id)["Job"]
        if info["Name"]!=name or info["BuId"]!=settings()["bu_id"] or info["BlId"]!=settings()["bl_id"]:
            raise RuntimeError("Returned job identity differs from the authorized request")
        run_id=info.get("MerlinJobId")
        if run_id:
            break
        if info["Status"].lower() in {"finished","failed","stopped","canceled","cancelled","killed","succeeded","completed","terminated"}:
            raise RuntimeError("Judge job ended before Merlin started: "+info["Status"])
        time.sleep(10)
    if not run_id:
        raise RuntimeError("No Merlin run ID for the independent job")
    if (work/"result.json").is_file():
        return
    try:
        wait_until(run_id,"-d "+ROOT,1800,cancel)
    except TimeoutError:
        # Quota admission may exceed one readiness polling window. Preserve its
        # queue position; the training request's cancellation still bounds it.
        info=bank("get","--job-id",job_id)["Job"]
        if info["Name"]!=name or info["BuId"]!=settings()["bu_id"] or info["BlId"]!=settings()["bl_id"]:
            raise RuntimeError("Queued allocation identity changed")
        if (info["Status"].lower()=="pending" and not (work/"dispatched").exists()
                and not (cancel and cancel.exists())):
            raise JudgeAdmissionPending("Existing NPU allocation is still queued") from None
        raise
    # Uploaded assets are content-hashed and opaque to the platform controller.
    if not (work/"dispatched").exists():
        upload(Path(settings()["support_archive"]),run_id)
        upload(source,run_id)
        run_in_pod(f"cd {ROOT} && echo '{sha}  {project.archive}' | sha256sum -c --status && "
                   f"printf '%s\\n' {sha} > candidate.sha256.new && mv candidate.sha256.new candidate.sha256 && echo POLAR_FILE_OK",run_id)
        (work/"dispatched").touch()
    wait_until(run_id,"-s "+ROOT+"/judge_out/qualification.json",1500,cancel)
    output=work/"native-results"
    subprocess.run([sys.executable,str(HERE/"fetch_verdict.py"),"judge_out",str(output),
                    "--run",run_id,"--seed",str(seed)],check=True,timeout=120)
    record=json.loads((output/"qualification.json").read_text())
    if record["candidate_sha256"]!=sha or record["seed"]!=seed or record.get("task_sha256")!=project.task_sha256:
        raise ValueError("Job returned a different candidate or benchmark seed")
    if project.backend == "cuda_cpp" and not record.get("infrastructure_failure"):
        if (record["metrics"].get("operator_backend") != project.backend
                or record["metrics"].get("device_name") != project.judge_device):
            raise ValueError("Independent judge returned a different GPU backend/device")
    record.update(job_id=job_id,run_id=run_id)
    perf=output/"performance.json"
    if perf.is_file():
        cases=json.loads(perf.read_text()).get("per_case",[])
        record["per_case"]=[{k:case.get(k) for k in ("case","uuid","shape","dtype","ref_us","asc_us","kernel_us","speedup")}
                            for case in cases[:project.cases_total]]
    verify=output/"verify_report.json"
    if verify.exists():
        cases=json.loads(verify.read_text())
        if "case_oks" in cases and (record["metrics"].get("correctness_ok")
                                    or record["metrics"].get("error_type")=="correctness_failed"):
            record["case_oks"]=cases["case_oks"]
        record["diagnostics"]=("\n".join(cases.get("comparisons",[])) or str(cases.get("error","")))[:6000]
    if not record.get("diagnostics"):
        err=output/"metrics_error.log"
        if err.exists():
            lines=err.read_text(errors="replace").splitlines()
            errors=[s for s in lines if "error:" in s or "undefined reference" in s or "Traceback" in s]
            record["diagnostics"]="\n".join((errors or lines[-20:])[:20])[:6000]
    reasons=runtime_diagnostics(output/"metrics_error.log")
    if reasons:
        record["diagnostics"]=(record.get("diagnostics","")[:3600]+"\n"+"\n".join("CANN: "+s for s in reasons)).strip()
    save(work/"result.json",record)
    try:
        run_in_pod(f"touch {ROOT}/collected && echo POLAR_FILE_OK",run_id)
    except (RuntimeError,subprocess.TimeoutExpired):
        pass  # the bounded collection window also returns the pod
    print("Independent result",record["ladder_reward"],record["metrics"].get("cases_passed"),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("work",type=Path)
    p.add_argument("seed",type=int)
    p.add_argument("cards",type=int,choices=[1,4])
    p.add_argument("name")
    p.add_argument("--existing-job")
    p.add_argument("--cancel",type=Path)
    a=p.parse_args()
    execute(a.work.resolve(),a.seed,a.cards,a.name,a.existing_job,a.cancel)
