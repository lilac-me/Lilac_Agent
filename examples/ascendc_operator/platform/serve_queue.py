"""Serve this experiment's authenticated shared queue with at most four sibling NPU jobs."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time

from build_job import HERE
from run_managed_judge import JudgeAdmissionPending, LocalSessionUnavailable, bank, execute, save
from skill_feedback import skill_feedback
from platform_cli import local_run as run
from uni_agent.ascendc.project import bind_project
from build_job import settings, validate_candidate

RUN=os.environ["UNI_AGENT_T2A_RUN"]
QUEUE=RUN+"/managed-queue"
TERMINAL={"finished","failed","stopped","canceled","cancelled","killed","succeeded","completed","terminated"}


class QueueTransportUnavailable(RuntimeError):
    """The queue connection failed; the request and any existing judge remain valid."""


def remote(code, *args):
    res=run(shlex.join(["python3","-c",code,*map(str,args)]),timeout=50)
    if res["is_timed_out"] or res["exit_code"] == 255:
        raise QueueTransportUnavailable("DevBox queue SSH connection interrupted")
    if res["exit_code"]:
        raise RuntimeError("DevBox queue operation failed")
    return res["stdout"]


def pending(job=None):
    submitted = Path(RUN) / "managed-submitted"
    if job is None and submitted.is_file():
        job = submitted.read_text().strip()
    code="""from pathlib import Path
import json,sys,re,os,time
q=Path(sys.argv[1]);q.mkdir(exist_ok=True)
if len(sys.argv)>2:
    job=sys.argv[2]
    log=q.parent/'logs'/('watch-'+job+'.log')
    states=[s for s in log.read_text(errors='replace').splitlines() if ' {"status":' in s] if log.exists() else []
    if (q.parent/'managed-submitted').read_text().strip()!=job or (states and json.loads(states[-1].split(' ',1)[1])['status'] not in ('PENDING','RUNNING')):
        print('null');sys.exit()
t=q/'.controller-heartbeat.new';t.write_text(str(time.time()));os.replace(t,q/'controller-heartbeat')
items=[]
for p in sorted(q.iterdir(),key=lambda p:p.stat().st_mtime):
    if re.fullmatch('[a-f0-9]{32}',p.name) and (p/'request.json').is_file() and not ((p/'result.json').exists() or (p/'infrastructure-error.json').exists()):
        if time.time()-(p/'request.json').stat().st_mtime>9*3600: (p/'cancel').touch()
        items.append((p.name,(p/'cancel').exists()))
print(json.dumps(items))"""
    return json.loads(remote(code,QUEUE,*([job] if job else [])))


def deliver(uid, filename, value):
    raw=json.dumps(value,ensure_ascii=False).encode()
    # Only structured verdicts and bounded diagnostics cross the training boundary.
    if len(raw)>40000:
        raise ValueError("Oversized judge response")
    code="""import os,sys,base64
from pathlib import Path
p=Path(sys.argv[1]);t=p.with_name('.'+p.name+'.new')
t.write_bytes(base64.b64decode(sys.argv[2],validate=True));os.replace(t,p)"""
    remote(code,QUEUE+"/"+uid+"/"+filename,base64.b64encode(raw).decode())


def deliver_compiler_log(uid, work, record):
    if record["metrics"].get("error_type") not in {"ascendc_compile_failed", "compile_failed"}:
        return
    source = work / "native-results" / "metrics_error.log"
    if not source.is_file():
        return
    raw = source.read_bytes()
    lines = raw.decode(errors="replace").splitlines()
    diagnostics = [s for s in lines if "error:" in s or "note:" in s or "undefined reference" in s]
    if diagnostics:
        record["diagnostics"] = "\n".join(dict.fromkeys(diagnostics))[:5500]
    # Keep the bounded inline verdict small. Supply the native compiler evidence separately.
    # For long logs, include the compiler's first error and the following instantiation stack.
    first_error = max(0, raw.find(b"error:"))
    start = min(max(0, first_error - 2000), max(0, len(raw) - 18000))
    chunk = raw[start:start + 18000]
    deliver(uid, "compiler-evidence.json", {
        "candidate_sha256": record["candidate_sha256"], "original_bytes": len(raw),
        "offset": start, "sha256": hashlib.sha256(chunk).hexdigest(),
        "data": base64.b64encode(chunk).decode("ascii"),
    })


def read_request(uid, work):
    code="""import base64,json,sys,re
from pathlib import Path
p=Path(sys.argv[1]);r=json.loads((p/'request.json').read_text())
assert re.fullmatch('[A-Za-z_][A-Za-z0-9_]*',r['op_name'])
f=p/(r['op_name']+'_impl.tar.gz')
assert f.is_file() and not f.is_symlink() and f.stat().st_size<=2000000
print(json.dumps([json.loads((p/'request.json').read_text()),base64.b64encode(f.read_bytes()).decode()]))"""
    request,payload=json.loads(remote(code,QUEUE+"/"+uid))
    raw=base64.b64decode(payload,validate=True)
    sha=hashlib.sha256(raw).hexdigest()
    if sha!=request["candidate_sha256"] or request["phase"] not in {"candidate","final"}:
        raise RuntimeError("Invalid queue request")
    project=bind_project(Path(RUN), request)
    validate_candidate(raw, project)
    (work/project.archive).write_bytes(raw)
    save(work/"request.json", request)
    return request


def stop_and_confirm(work):
    state=work/"platform.json"
    if not state.exists():
        return not (work/"creation-started").exists()
    job_id=json.loads(state.read_text())["job_id"]
    job=bank("get","--job-id",job_id)["Job"]
    if job["Name"]!="uni-polar-"+work.name or job["BuId"]!=settings()["bu_id"] or job["BlId"]!=settings()["bl_id"]:
        raise RuntimeError("Refusing to terminate an unrelated job")
    if job["Status"].lower() not in TERMINAL:
        bank("stop","--job-id",job_id,"--dangerously-skip-confirmation")
        while bank("get","--job-id",job_id)["Job"]["Status"].lower() not in TERMINAL:
            time.sleep(5)
    save(work/"released.json",{"job_id":job_id})
    return True


def wait_for_release(uid, root, job_id):
    """Keep the allocation reserved through auth loss and controller restart."""
    while True:
        try:
            state=bank("get","--job-id",job_id)["Job"]["Status"].lower()
            if state in TERMINAL:
                save(root/uid/"released.json",{"job_id":job_id})
                return
        except LocalSessionUnavailable:
            pass
        time.sleep(5)


def unreleased_allocations(root):
    # platform.json is retained after feedback delivery. The remote queue may
    # already have consumed that ticket, so pending() alone cannot account for it.
    leases={}
    for path in root.glob("*/platform.json"):
        if not re.fullmatch(r"[a-f0-9]{32}",path.parent.name):
            continue
        job_id=json.loads(path.read_text())["job_id"]
        released=path.parent/"released.json"
        if not released.exists() or json.loads(released.read_text()).get("job_id")!=job_id:
            leases[path.parent.name]=job_id
    return leases


def unresolved_submissions(root, futures):
    """Reserve a slot until an interrupted create can be identified by its unique request name."""
    unknown={p.parent.name:p.parent for p in root.glob("*/creation-started")
             if p.parent.name not in futures and not (p.parent/"platform.json").exists()}
    if not unknown:
        return set()
    page=1
    while unknown:
        result=bank("list","--page",str(page),"--page-size","100")
        for item in result["Jobs"]:
            uid=item["Name"].removeprefix("uni-polar-")
            if uid not in unknown or item["Name"]!="uni-polar-"+uid or (item["BuId"],item["BlId"])!=(settings()["bu_id"],settings()["bl_id"]):
                continue
            work=unknown[uid]
            retired=work/"retired-platforms.json"
            if retired.exists() and item["JobId"] in {x["job_id"] for x in json.loads(retired.read_text())}:
                continue
            unknown.pop(uid)
            params=json.loads((work/"platform-request.json").read_text())["CustomJob"]["JobParam"]["Env"]
            digest=hashlib.sha256((work/(params["UNI_AGENT_OP_NAME"]+"_impl.tar.gz")).read_bytes()).hexdigest()
            if params["POLAR_CANDIDATE_SHA256"]!=digest:
                raise ValueError("Interrupted submission archive has changed")
            save(work/"platform.json",{"job_id":item["JobId"],"sha256":digest,"seed":int(params["UNI_AGENT_WORKLOAD_SEED"])})
        if page*100>=result["Total"]:
            break
        page+=1
    return set(unknown)


def cpu_compile(uid, request):
    raise ValueError("CPU compile adapter is not enabled in the portable controller")


def serve_one(uid, root, use_cpu, judge_cards=1, *, preflight_only=False):
    if not re.fullmatch(r"[a-f0-9]{32}",uid):
        raise ValueError("Unexpected request identifier")
    work=root/uid
    work.mkdir(exist_ok=True)
    try:
        request=read_request(uid,work)
        preflight=work/"cpu-preflight.json"
        checked=preflight.exists()
        if checked:
            previous=json.loads(preflight.read_text())
            if any(previous.get(k)!=request[k] for k in ("candidate_sha256","seed","phase")):
                raise ValueError("Preflight belongs to a different request")
        if not (work/"result.json").exists():
            record=None
            if use_cpu and not checked and request["phase"]=="candidate" and not (work/"creation-started").exists() and not (work/"platform.json").exists():
                record=cpu_compile(uid,request)
            if record is not None:
                save(work/"result.json",record)
            elif preflight_only:
                # No successful score is inferred on CPU. A compile pass or an
                # unavailable preflight still needs the isolated native judge.
                save(preflight,{k:request[k] for k in ("candidate_sha256","seed","phase")})
                return
            else:
                execute(work,request["seed"],judge_cards,"uni-polar-"+uid,None,work/"cancel")
        record=json.loads((work/"result.json").read_text())
        if record["infrastructure_failure"] or record["ladder_reward"] is None:
            raise RuntimeError("Independent job did not produce a score: "+str(record["metrics"].get("error_type")))
        if "polar_skill_feedback" not in record:
            record["polar_skill_feedback"]=skill_feedback(work,record)
            save(work/"result.json",record)
        deliver_compiler_log(uid,work,record)
        deliver(uid,"result.json",record)
        if record.get("executor")=="isolated_cpu_polar_compile":
            return
        # The policy can use validated diagnostics while the platform releases the card.
        # This executor slot stays occupied until the job is actually terminal.
        wait_for_release(uid,root,record["job_id"])
    except (LocalSessionUnavailable, QueueTransportUnavailable, JudgeAdmissionPending) as exc:
        # A lost connection/acknowledgment does not invalidate a judge result.
        # The same ticket resumes from platform.json/result.json after reconnecting.
        print("Preserving judge request for retry",uid,type(exc).__name__,flush=True)
        time.sleep(15)
        return
    except Exception as exc:
        if not stop_and_confirm(work):
            raise RuntimeError("Ambiguous submission. Reconcile the job by name before reusing this slot.") from exc
        deliver(uid,"infrastructure-error.json",{"reason":str(exc)[:1200]})
        print("Judge infrastructure failure",uid,type(exc).__name__,flush=True)


def judge_slots(judge_cards, qualification_pending=False):
    if judge_cards not in (1,4):
        raise ValueError("Judge allocations must use one or four devices")
    return (settings()["max_cards"]-int(qualification_pending))//judge_cards


def preflight_one(uid, root, use_cpu):
    serve_one(uid,root,use_cpu,preflight_only=True)


def needs_preflight(root, uid, use_cpu):
    work=root/uid
    return use_cpu and not any((work/n).exists() for n in ("platform.json","creation-started")) and (
        (work/"result.json").exists() or not (work/"cpu-preflight.json").exists())


def probe_platform_health():
    # Idle controllers also need an authentication probe; a heartbeat alone
    # cannot authorize starting a long training run after a CLI session expires.
    bank("list", "--page", "1", "--page-size", "1")
    site = settings()
    save(Path(RUN) / "controller/platform-health.json", {"checked_at": time.time(), "reachable": True,
         "operator_backend": site.get("operator_backend", "ascendc"), "judge_device": site.get("expected_device")})


def main(root, finish, qualification, use_cpu, wait_for_owner, job=None, judge_cards=1):
    if use_cpu:
        raise ValueError("Portable controller requires isolated native jobs; omit --cpu-compile")
    root.mkdir(parents=True,exist_ok=True)
    lock=(root/"controller.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX if wait_for_owner else fcntl.LOCK_EX|fcntl.LOCK_NB)
    print("Queue owner active: persistent-cluster-controller-v1",RUN,"training_job="+str(job),"cpu_preflight=2","judge_cards="+str(judge_cards),"pending_admission=preserve",flush=True)
    futures={}
    preflights={}
    qualification_pending=bool(qualification)
    training_finished=False
    last_platform_probe = 0
    with lock, ThreadPoolExecutor(max_workers=judge_slots(judge_cards)) as pool, ThreadPoolExecutor(max_workers=2) as cpu_pool:
        while (not training_finished and not finish.exists()) or futures or preflights:
            for active in (futures,preflights):
                for uid in list(active):
                    if active[uid].done():
                        try:
                            active.pop(uid).result()
                        except (RuntimeError, OSError, ValueError, subprocess.SubprocessError) as error:
                            print("Retrying original judge request",uid,type(error).__name__,flush=True)
            all_active={**futures,**preflights}
            try:
                waiting=pending(job)
                if time.monotonic() - last_platform_probe > 60:
                    probe_platform_health()
                    last_platform_probe = time.monotonic()
                if waiting is None:
                    training_finished=True
                    for uid in all_active:
                        (root/uid/"cancel").touch()
                    waiting=[]
                unresolved=unresolved_submissions(root,all_active) if waiting else set()
                if qualification_pending and any(not cancelled for _,cancelled in waiting):
                    state=json.loads((qualification/"platform.json").read_text())
                    qualification_pending=bank("get","--job-id",state["job_id"])["Job"]["Status"].lower() not in TERMINAL
                leases=unreleased_allocations(root)
            except (OSError,RuntimeError,ValueError,subprocess.SubprocessError):
                time.sleep(8)
                continue
            # Reattach existing allocations before admitting any new native job.
            # Completed verdicts may still own cards even though the policy has
            # removed their requests from the pending queue. Release checks use
            # only the platform API and never rerun a candidate or alter a score.
            pending_ids={uid for uid,_ in waiting}
            for uid,job_id in leases.items():
                if uid not in all_active and uid not in pending_ids and len(futures)<judge_slots(judge_cards):
                    futures[uid]=pool.submit(wait_for_release,uid,root,job_id)
            all_active={**futures,**preflights}
            reserved=set(leases)|set(futures)|set(unresolved)
            for uid,cancel in sorted(waiting,key=lambda item:item[0] not in reserved):
                if uid in unresolved:
                    continue
                if cancel:
                    (root/uid).mkdir(exist_ok=True)
                    (root/uid/"cancel").touch()
                    if uid not in all_active:
                        try:
                            if stop_and_confirm(root/uid):
                                deliver(uid,"infrastructure-error.json",{"reason":"Training session cancelled this judgment"})
                        except (RuntimeError,OSError,ValueError,subprocess.SubprocessError):
                            continue
                elif uid not in all_active and not finish.exists():
                    if needs_preflight(root,uid,use_cpu):
                        if len(preflights)<2:
                            preflights[uid]=cpu_pool.submit(preflight_one,uid,root,use_cpu)
                    elif (uid in reserved and len(futures)<judge_slots(judge_cards)
                          or len(reserved)<judge_slots(judge_cards,qualification_pending)):
                        futures[uid]=pool.submit(serve_one,uid,root,use_cpu,judge_cards)
                        reserved.add(uid)
            time.sleep(4)


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("root",type=Path);parser.add_argument("finish",type=Path)
    parser.add_argument("--one-card-qualification",type=Path)
    parser.add_argument("--cpu-compile",action="store_true")
    parser.add_argument("--wait-for-owner",action="store_true")
    parser.add_argument("--job",help="Stop with the matching Ray training job")
    parser.add_argument("--judge-cards",type=int,choices=(1,4),default=1,help="Devices per isolated job; total concurrent device budget remains four")
    a=parser.parse_args();main(a.root,a.finish,a.one_card_qualification,a.cpu_compile,a.wait_for_owner,a.job,a.judge_cards)
