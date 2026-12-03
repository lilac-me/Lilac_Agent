"""Iterate on a PyTorch→AscendC project with Polar running in disposable NPU jobs."""
import asyncio
import base64
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import tarfile
import time
from uuid import uuid4

import httpx

from examples.ascendc_operator import sdk_reference
from examples.ascendc_operator.qualification import followed_initial_route
from uni_agent.tasks.ascendc.managed import managed_judge_result
from uni_agent.ascendc.project import bind_project, current_project


HOST = "Gelu/kernel/op_host/Gelu.cpp"
DEVICE = "Gelu/kernel/op_kernel/Gelu_kernel.cpp"
EDITABLE = (HOST, DEVICE)
MAX_TURNS = 120
RUNNER_REVISION = "general-kernelgen-20261127"
BASE = "/opt/workspace/agent_workdir/"
EVAL_COMMAND = "bash /opt/workspace/agent_workdir/tools/ascendc_eval_pipeline.sh --op_name Gelu --impl output/submission/Gelu_impl.tar.gz --out_dir judge_out"


def tool(name, description, fields, optional=(), typed=None):
    return {"name":name, "description":description, "input_schema":{"type":"object",
            "properties":{**{k:{"type":"string"} for k in (*fields,*optional)}, **(typed or {})},
            "required":list(fields),"additionalProperties":False}}


TOOLS = [tool("Read","Read a workspace source file or a task skill, or list a directory. Use offset and limit to read specific lines.",["file_path"],
              typed={"offset":{"type":"integer","minimum":0},"limit":{"type":"integer","minimum":1}}),
         tool("Glob","Find matching files in the workspace, task skills or installed SDK references.",["pattern"],["path"]),
         tool("Grep","Search sources or SDK references with a regular expression. Choose file names or matching lines and their context.",["pattern"],["path"],
              typed={"output_mode":{"enum":["content","files_with_matches"],"type":"string"},
                     "head_limit":{"type":"integer","minimum":1,"maximum":160},
                     "-C":{"type":"integer","minimum":0,"maximum":12},"-n":{"type":"boolean"},"-i":{"type":"boolean"}}),
         tool("Skill","Invoke an installed task skill. Pass output_dir and, for repairs, the error and its evidence paths in args.",["skill"],["args"]),
         tool("Bash","Run the fixed Polar evaluator command from CLAUDE.md on the dedicated judge.",["command"]),
         tool("Write","Write an implementation file listed as editable for this task.",["file_path","content"]),
         tool("Edit","Replace an exact literal string within an editable implementation file.",["file_path","old_string","new_string"]),
         tool("SubmitProject","Submit both full source files together to the independent Polar judge.",["host","device"]),
         tool("CheckProject","Build and evaluate the current project. Returns actual compiler/device diagnostics.",[]),
         tool("Finish","Select the best measured submission and run the independent final judge.",[])]


def is_evaluator_command(command):
    project = current_project.get()
    try:
        args = shlex.split(command.replace("\\\n", " "))
    except (AttributeError,ValueError):
        return False
    if args[:2] == ["cd", BASE.rstrip("/")] and args[2:3] == ["&&"]:
        args=args[3:]
    if args[:1] == ["bash"]:
        args=args[1:]
    if not args or args[0].removeprefix(BASE).removeprefix("./") != project.evaluator:
        return False
    options = [a for a in args[1:] if a!="--incremental"]
    return len(options)==6 and dict(zip(options[::2],options[1::2])) == {
        "--op_name":project.op_name,"--impl":"output/submission/"+project.archive,"--out_dir":"judge_out"}


def read_file(stage, project, raw, page=None):
    task = current_project.get()
    name = raw.removeprefix(BASE).removeprefix("./")
    if name == task.op_name+"/model.py":
        name = "input/"+task.op_name+".py"
    sdk_path = sdk_reference.logical_path(name)
    if sdk_path is not None:
        return sdk_reference.read(stage, sdk_path, page)
    if name in ("", "."):
        return "input/\n"+task.op_name+"/\n.claude/skills/\n.claude/workflows/\nCLAUDE.md"
    if name == "CLAUDE.md":
        return sdk_reference.read_text_page(stage/name,page)
    parts = Path(name).parts
    if name in task.editable:
        return sdk_reference.read_text_page(project/name,page,legacy_limit=-1)
    if name in {"judge_out/metrics.json","judge_out/metrics_error.log","judge_out/performance.json","judge_out/task_state.json"}:
        report = project/name
        return sdk_reference.read_text_page(report,page) if report.is_file() else "Run the fixed Polar evaluator to produce this report."
    if not parts or ".." in parts or Path(name).is_absolute():
        return "Use a relative project path."
    target = (stage/name).resolve()
    roots = [stage/task.op_name, stage/"input", stage/".claude/skills", stage/".claude/workflows"]
    if not any(target.is_relative_to(r.resolve()) for r in roots):
        return "Read input/, "+task.op_name+"/, .claude/skills/ or .claude/workflows/."
    if target.is_dir():
        return "\n".join(sorted(f.name for f in target.iterdir())[:170])
    if target.is_file() and target.suffix in {".cpp",".cu",".h",".py",".md",".txt",".json",".sh"}:
        return sdk_reference.read_text_page(target,page)
    return "No such project document. Read the parent directory to see its entries."


def search_files(stage, project, kind, args):
    pattern, scope = args.get("pattern"), args.get("path","")
    if not isinstance(pattern,str) or not 0<len(pattern)<=256 or not isinstance(scope,str):
        return "Supply a search pattern and optional workspace directory."
    try:
        grep = sdk_reference.GrepOptions.from_tool(args) if kind=="Grep" else None
    except ValueError as error:
        return str(error)
    limit = grep.limit if grep else 40
    scope="" if scope.rstrip("/")==BASE.rstrip("/") else scope.removeprefix(BASE).removeprefix("./").rstrip("/")
    if scope==".": scope=""
    if sdk_reference.logical_path(scope) is not None or (not scope and sdk_reference.logical_path(pattern) is not None):
        return sdk_reference.search(stage,kind,pattern,scope,grep)
    if scope in ("docs/api","include","examples","impl"):
        return sdk_reference.search(stage,kind,pattern,scope,grep)
    if Path(scope).is_absolute() or any(p in ("..",".git") for p in Path(scope).parts):
        return "Choose a project directory or /opt/asc-devkit."
    roots={".claude/skills":stage,".claude/workflows":stage,"input":stage,current_project.get().op_name:project,"judge_out":project}
    hits=[]
    for name,base in roots.items():
        if scope and scope!=name and not scope.startswith(name+"/") and not name.startswith(scope+"/"):
            continue
        directory=(base/(scope if scope.startswith(name) else name)).resolve()
        if not directory.is_relative_to((base/name).resolve()) or not directory.exists(): continue
        command=["rg","--no-config","--hidden","--glob","!**/.git/**","--glob","!**/references/asc-devkit/**"]
        if kind=="Glob":
            command+=["--files","--glob",pattern,"--",str(directory)]
        else:
            command += [*grep.flags(legacy_matches=2),"--max-filesize","1M","--",pattern,str(directory)]
        try:
            result=sdk_reference.run_rg(command)
        except (OSError,subprocess.TimeoutExpired):
            return "Search unavailable. Use Read on the parent directory."
        if result.returncode not in (0,1):
            return "Search failed. Check the expression and its directory."
        logical = scope if scope.startswith(name) else name
        for line in result.stdout.splitlines():
            if line == str(directory) or line.startswith(tuple(str(directory)+suffix for suffix in ("/", ":", "-"))):
                hits.append((logical+line[len(str(directory)):])[:650])
                if len(hits)==limit:return "\n".join(hits)
    if grep and grep.mode!="legacy" and scope in ("",".claude",".claude/skills",".claude/skills/ascendc-docs-search",
                                                   ".claude/skills/ascendc-docs-search/references"):
        sdk_hits = sdk_reference.search(stage,"Grep",pattern,sdk_reference.MOUNT,grep)
        hits.extend(line for line in sdk_hits.splitlines() if line.startswith("/opt/asc-devkit/"))
        hits = hits[:limit]
    return "\n".join(hits) or "No matching workspace file. Use Read on the parent directory."


def pack(project, stage, output):
    name = current_project.get().op_name
    with tarfile.open(output,"w:gz") as archive:
        for path in sorted((project/name).rglob("*")):
            if path.is_file() and not path.is_symlink():
                archive.add(path,arcname=str(path.relative_to(project)))
        archive.add(stage/("input/"+name+".py"),arcname="__polar_reference/model.py")
        archive.add(stage/("input/"+name+".json"),arcname="__polar_reference/cases.json")


def trajectory_exhausted(body):
    """A per-request generation cap is not the session's 256K trajectory cap."""
    if body.get("stop_reason") != "max_tokens":
        return False
    if current_project.get().task_id is None:
        return True  # Preserve the historical GELU/replay behavior.
    usage = body.get("usage") or {}
    counts = [usage.get("input_tokens"), usage.get("output_tokens")]
    if any(type(n) is not int or n < 0 for n in counts) or not counts[1]:
        return True
    return sum(counts) >= int(os.getenv("UNI_AGENT_CONTEXT_TOKENS", "262144"))


async def judge(queue, package, seed, phase):
    task = current_project.get()
    request_id = uuid4().hex
    pending = queue / (".pending-"+request_id)
    ready = queue / request_id
    pending.mkdir()
    shutil.copyfile(package,pending/task.archive)
    sha = hashlib.sha256(package.read_bytes()).hexdigest()
    (pending/"request.json").write_text(json.dumps({"seed":seed,"candidate_sha256":sha,"phase":phase,**task.metadata}))
    pending.rename(ready)
    try:
        async with asyncio.timeout(9*3600):
            while not (ready/"result.json").is_file():
                if (ready/"infrastructure-error.json").is_file():
                    raise RuntimeError((ready/"infrastructure-error.json").read_text()[:1500])
                await asyncio.sleep(4)
        record = json.loads((ready/"result.json").read_text())
        result = managed_judge_result(record,job_id=record["job_id"],candidate_sha256=sha,seed=seed,
                                      **task.judge_identity,
                                      **({"expected_cases":task.cases_total, "task_sha256":task.task_sha256} if task.task_id else {}))
        evidence = ready/"compiler-evidence.json"
        if evidence.is_file():
            report = json.loads(evidence.read_text())
            chunk = base64.b64decode(report["data"], validate=True)
            if report["candidate_sha256"] != sha or hashlib.sha256(chunk).hexdigest() != report["sha256"]:
                raise ValueError("Compiler evidence does not match the measured candidate")
            note = ""
            if len(chunk) != report["original_bytes"]:
                note = f"[Compiler log excerpt starting at byte {report['offset']} of {report['original_bytes']}]\n"
            record["native_compiler_log"] = note + chunk.decode(errors="replace")
        return result, record
    except BaseException:
        (ready/"cancel").touch()
        raise


async def run_episode(**kwargs):
    """Bind a task for this coroutine; concurrent operators never share mutable globals."""
    run = Path(os.environ["UNI_AGENT_T2A_RUN"])
    task = bind_project(run, kwargs["tools_kwargs"]["task"]["metadata"])
    token = current_project.set(task)
    try:
        return await _run_episode(**kwargs)
    finally:
        current_project.reset(token)


async def _run_episode(*, session, raw_prompt, tools_kwargs, model_name, qualification_source=None,
                      qualification_goal="correctness", qualification_initial_judgment=None, **_):
    if qualification_goal not in {"correctness", "reward_signal"}:
        raise ValueError("Unknown qualification goal")
    run = Path(os.environ["UNI_AGENT_T2A_RUN"])
    queue = Path(os.environ["UNI_AGENT_T2A_JUDGE_QUEUE"])
    task = current_project.get()
    metadata = tools_kwargs["task"]["metadata"]
    seed = metadata.get("workload_seed", metadata.get("gelu_seed"))
    if type(seed) is not int or not 0 <= seed < 2**31:
        raise ValueError("Invalid workload seed")
    stage = task.stage
    editable = task.editable
    core_files = (task.host, task.device)
    evaluator_command = task.command
    started = time.monotonic()
    judge_seconds = 0.0
    generation_budget = int(os.getenv("UNI_AGENT_GENERATION_CHECKS", "40"))
    optimization_budget = int(os.getenv("UNI_AGENT_OPTIMIZATION_CHECKS", "4"))
    turn_budget = int(os.getenv("UNI_AGENT_MAX_TURNS", str(MAX_TURNS)))
    if min(generation_budget, optimization_budget, turn_budget) < 1:
        raise ValueError("Episode budgets must be positive")
    profile = os.environ.get("UNI_AGENT_T2A_INFERENCE_PROFILE", "legacy")
    if profile not in {"legacy", "vime"}:
        raise ValueError("Unknown AscendC inference profile")
    context_loading = os.getenv("UNI_AGENT_T2A_CONTEXT_LOADING", "inline")
    if context_loading not in {"inline", "tools"}:
        raise ValueError("Unknown AscendC context loading mode")
    output_budget = int(os.getenv("UNI_AGENT_MAX_OUTPUT_TOKENS", "65536" if profile == "vime" else "8192"))
    if not 1 <= output_budget <= 65536:
        raise ValueError("Invalid per-request output budget")
    episode = run/"managed-episodes"/uuid4().hex
    episode.mkdir(parents=True)
    (episode/"session.json").write_text(json.dumps({"session_id":session.session_id,"seed":seed,**task.metadata,
                                                    "runner_revision":RUNNER_REVISION,"runner_pid":os.getpid(),
                                                    "inference_profile":profile,"max_output_tokens":output_budget,
                                                    "context_loading":context_loading,
                                                    "qualification_goal":qualification_goal if qualification_source is not None else None,
                                                    "qualification_system_scope":"minimal_revision_v1" if qualification_source is not None and qualification_goal == "reward_signal" else None}))
    shutil.copytree(stage/task.op_name,episode/task.op_name)
    if qualification_source is not None:
        for name in editable:
            (episode/name).write_bytes((qualification_source/name).read_bytes())
    role = (stage/"CLAUDE.md").read_text()
    if qualification_source is not None and qualification_goal == "reward_signal":
        role += (
            "\n\nAcceptance-run scope: validate one source correction and the real compiler/NPU reward path. "
            "Read the supplied failure evidence and invoke its required skills, then make one minimal justified "
            "source correction and call CheckProject immediately. A positive native compile/device score "
            "completes this acceptance even when some or all numerical cases still fail. Defer further "
            "accuracy and performance optimization to the training episodes. This acceptance scope takes "
            "precedence over the role's full-correctness and performance completion objectives for this run."
        )
    skills = {p.parent.name for p in (stage/".claude/skills").glob("*/SKILL.md")}
    translator = ".claude/skills/"+task.translator+"/SKILL.md"
    if context_loading == "inline":
        initial = "\n\n".join(n+"\n"+read_file(stage,episode,n) for n in (translator, "input/"+task.op_name+".py",*editable))
        initial += "\nThe original role and translator skill are loaded. "
    else:
        initial = ("The original role is loaded. Read the task and implementation files as needed: "
                   + ", ".join(("input/"+task.op_name+".py", *editable))
                   + ". Invoke the applicable installed skills with Skill to load their instructions. ")
    messages = [dict(item) for item in raw_prompt]
    messages[-1]["content"] += ("\n\n"+initial+
        "Use Skill by name, Read for files, and Write or Edit for these implementation files: "+", ".join(editable)+". "
        "A completed host/device pair is submitted to the fixed Polar evaluator immediately after the first write of both files. "
        "For later measurements use Bash with this fixed command: "+evaluator_command+". "
        "CheckProject and SubmitProject use the same evaluator. Read polar_skill_feedback.guidance after each check. "
        "Call the named skills for the diagnosed failure, follow any conditional references, then edit and check the revised source. "
        "Installed skills: "+", ".join(sorted(skills))+".")
    reads, history = [], []
    best = None
    opt_checks = 0
    gen_checks = 0
    cache = {}
    changed = set()
    reward_signal = None

    def source_key():
        return tuple(hashlib.sha256((episode/name).read_bytes()).hexdigest() for name in editable)

    initial_key = source_key()
    if qualification_initial_judgment is not None:
        if qualification_source is None:
            raise ValueError("A cached initial verdict is only valid for failed-source qualification")
        source_dir = Path(qualification_initial_judgment)
        measured = source_dir/task.archive
        package = episode/"candidate-01.tar.gz"
        pack(episode,stage,package)
        def contents(path):
            with tarfile.open(path) as tar:
                files = [m for m in tar if m.isfile()]
                if len({m.name for m in files}) != len(files):
                    raise ValueError("Duplicate files in cached qualification archive")
                return {m.name:tar.extractfile(m).read() for m in files}
        if contents(package) != contents(measured):
            raise ValueError("The cached judgment is not for the same complete initial project")
        record = json.loads((source_dir/"result.json").read_text())
        shutil.copyfile(measured,package)
        result = managed_judge_result(record,job_id=record["job_id"],
                                      candidate_sha256=hashlib.sha256(package.read_bytes()).hexdigest(),seed=seed,
                                      **task.judge_identity,
                                      **({"expected_cases":task.cases_total, "task_sha256":task.task_sha256} if task.task_id else {}))
        cache[initial_key] = (package,result,record)
        gen_checks = 1

    async def measure(*, terminal=False):
        nonlocal best,opt_checks,gen_checks,reward_signal,judge_seconds
        if set(core_files)-changed and not terminal:
            return "Complete both implementation placeholders before checking."
        key = source_key()
        number = len(history)+1
        cached = key in cache
        if cached:
            entry = cache[key]
        else:
            if best and best[1].accuracy:
                opt_checks += 1
            else:
                gen_checks += 1
            package = episode / f"candidate-{number:02d}.tar.gz"
            pack(episode,stage,package)
            judge_started = time.monotonic()
            result, record = await judge(queue,package,seed,"candidate")
            judge_seconds += time.monotonic() - judge_started
            entry = (package,result,record)
            cache[key] = entry
        package,result,record = entry
        if best is None or result.reward > best[1].reward:
            best = entry
        route = dict(record["polar_skill_feedback"])
        feedback = {"attempt":number,"source_archive":package.name,"job_id":record["job_id"],
                    "polar_skill_feedback":route,"cached":cached,
                    "candidate_sha256":result.extra_info["candidate_sha256"],"score":result.reward,"best_score":best[1].reward,
                    "cases_passed":result.extra_info["cases_passed"],"cases_total":result.extra_info["cases_total"],
                    "speedup_vs_torch":result.extra_info["speedup_vs_torch"],"error_type":result.extra_info["error_type"],
                    "compile_ok":record.get("metrics", {}).get("ast_check_ok") is True and
                    record.get("metrics", {}).get("error_type") not in {"ascendc_compile_failed", "compile_failed"},
                    "diagnostics":record.get("diagnostics","")[:6000],
                    "per_case":record.get("per_case",[]),"generation_remaining":max(0,generation_budget-gen_checks),
                    "optimization_remaining":max(0,optimization_budget-opt_checks)}
        speed = best[1].extra_info.get("speedup_vs_torch") or 0
        complete = (opt_checks>=optimization_budget or speed>=1.1) if best[1].accuracy else gen_checks>=generation_budget
        if result.accuracy and speed<1.1 and opt_checks<optimization_budget:
            route["performance_guidance"]="调用 Skill "+task.profiling_skill+"，读取逐 case 性能数据并修改源码后复测。"
            route["skills"]=list(dict.fromkeys([*route["skills"],task.profiling_skill]))
        if qualification_source is not None and result.accuracy:
            complete=True
        if (qualification_source is not None and qualification_goal == "reward_signal"
                and key != initial_key and not cached and result.extra_info.get("cases_total") == task.cases_total
                and math.isfinite(result.reward) and result.reward > 0):
            followed = bool(history) and followed_initial_route(history[0]["polar_skill_feedback"], reads)
            if followed:
                reward_signal = {"job_id":record["job_id"], "candidate_sha256":feedback["candidate_sha256"],
                                 "score":result.reward, "cases_passed":feedback["cases_passed"],
                                 "cases_total":feedback["cases_total"], "attempt":number,
                                 "source_archive":package.name, "reward_parity_verified":True}
                complete = True
        feedback.update(task_complete=complete,next_step="finish" if complete else ("optimize" if best[1].accuracy else "repair"))
        if cached:
            feedback["cache_note"]="Source is unchanged. This is the previous verdict; edit the implementation before measuring again."
        history.append(feedback)
        feedback_path = episode/f"feedback-{number:02d}.json"
        feedback_path.with_suffix(".new").write_text(json.dumps(feedback,ensure_ascii=False))
        feedback_path.with_suffix(".new").replace(feedback_path)
        reports = episode/"judge_out"
        reports.mkdir(exist_ok=True)
        for name,value in (("metrics.json",record["metrics"]),("performance.json",feedback["per_case"]),("task_state.json",feedback)):
            (reports/name).write_text(json.dumps(value,ensure_ascii=False))
        native_log = record.get("native_compiler_log", feedback["diagnostics"])
        (reports/"metrics_error.log").write_text(native_log)
        if "native_compiler_log" in record:
            (episode/f"feedback-{number:02d}-native-metrics_error.log").write_text(native_log)
        return json.dumps(feedback,ensure_ascii=False)

    if qualification_source is not None:
        changed.update(editable)
        feedback=await measure()
        if best[1].accuracy:
            raise ValueError("The qualification starting point must actually fail the independent judge")
        messages[-1]["content"] += (
            ("\nResume the existing CUDA implementation using the installed GPU skills. " if task.backend == "cuda_cpp"
             else "\nResume the existing policy-authored implementation at Phase 4.4 of CLAUDE.md. ") +
            "Both C++ files in the workspace are the implementation just measured by Polar. Read the reported "
            "error in judge_out/metrics_error.log and follow polar_skill_feedback.guidance. "
            f"Pass output_dir={task.op_name}/ and the error and evidence paths in Skill args. "
            "Use only references needed for this failure, apply a source correction, and run the "
            "fixed evaluator on the revision. " +
            ("This qualification checks the reward pipeline after one revised implementation has a real device verdict.\n"
             if qualification_goal == "reward_signal" else f"The qualification target is all {task.cases_total} numerical cases.\n") + feedback)
    done = False
    stop_reason = "turn_limit"
    timeout = httpx.Timeout(7200 if profile=="vime" else 3600, connect=30, write=90, pool=60)
    async with httpx.AsyncClient(trust_env=False,timeout=timeout) as client:
        for turn in range(turn_budget):
            response = await client.post(session.base_url+"/messages",json={
                "model":model_name,"system":role,"messages":messages,"tools":TOOLS,"max_tokens":output_budget})
            response.raise_for_status()
            body=response.json()
            usage=body.get("usage")
            if usage and "input_tokens" in usage and "output_tokens" in usage:
                with (episode/"turn-usage.jsonl").open("a") as log:
                    log.write(json.dumps({"turn":turn,"input_tokens":usage["input_tokens"],
                                          "output_tokens":usage["output_tokens"]})+"\n")
            blocks=body["content"]
            if body.get("stop_reason")=="max_tokens" and not any(
                    b.get("type")=="tool_use" or b.get("text","").strip() or
                    (task.task_id and b.get("thinking", "").strip()) for b in blocks):
                stop_reason="token_limit" if trajectory_exhausted(body) else "request_token_limit"
                break
            messages.append({"role":"assistant","content":blocks})
            answers=[]
            for b in blocks:
                if b.get("type")!="tool_use":
                    continue
                name, args = b["name"], b.get("input",{})
                valid_args = isinstance(args,dict)
                args = args if valid_args else {}
                file = str(args.get("file_path",args.get("path",""))).removeprefix(BASE).removeprefix("./")
                details = {k:(v[:4000] if isinstance(v,str) else v) for k,v in args.items()
                           if k in {"command","pattern","path","offset","limit","output_mode","head_limit"}}
                with (episode/"tool-usage.jsonl").open("a") as log:
                    log.write(json.dumps({"turn":turn,"tool":name,"file":file,"skill":args.get("skill",""),
                                          "details":details})+"\n")
                text = "Choose an available tool. CheckProject runs the official build and device tests."
                if not valid_args:
                    text="Tool input must be a JSON object with the tool's required fields."
                elif name=="Skill":
                    skill = args.get("skill","")
                    if isinstance(skill,str) and skill in skills:
                        reads.append(skill)
                        text=read_file(stage,episode,".claude/skills/"+skill+"/SKILL.md")
                        skill_digest = hashlib.sha256(text.encode()).hexdigest()
                        if os.getenv("UNI_AGENT_DEDUP_SKILLS", "0") == "1" and reads.count(skill) > 1:
                            text=("This skill's unchanged instructions were already loaded earlier in this session. "
                                  "Use Read on .claude/skills/"+skill+"/SKILL.md for a specific section. "
                                  "Follow the current failure's evidence and routing context below.")
                        supplied=args.get("args","")
                        if not isinstance(supplied,str): supplied=""
                        invocation={"skill":skill,"args":supplied,"output_dir":task.op_name+"/"}
                        if history:
                            last=history[-1]
                            invocation.update(error_type=last["error_type"],candidate_sha256=last["candidate_sha256"],
                                evidence=["judge_out/metrics.json","judge_out/metrics_error.log","judge_out/task_state.json"],
                                next_step=last["next_step"],polar_skill_feedback=last["polar_skill_feedback"])
                        with (episode/"skill-events.jsonl").open("a") as log:
                            log.write(json.dumps({"turn":turn,"skill":skill,"args":supplied,"content_sha256":skill_digest,
                                "after_attempt":len(history),"candidate_sha256":history[-1]["candidate_sha256"] if history else None})+"\n")
                        text += "\n\nSkill invocation\n"+json.dumps(invocation,ensure_ascii=False)
                    else:
                        text="Installed skills: "+", ".join(sorted(skills))
                elif name=="Read":
                    if file.startswith(".claude/skills/"):
                        reads.append(file)
                    page=args if profile=="vime" or "offset" in args or "limit" in args else None
                    text=read_file(stage,episode,file,page)
                elif name in {"Glob","Grep"}:
                    text=search_files(stage,episode,name,args)
                elif name in {"Write","Edit"} and file in editable:
                    src=(episode/file).read_text()
                    if name=="Edit":
                        old,new=args.get("old_string"),args.get("new_string")
                        code=(src.replace(old,new,1) if isinstance(old,str) and old and isinstance(new,str)
                              and src.count(old)==1 else "")
                    else:
                        code=args.get("content","")
                    if isinstance(code,str) and 15<len(code.encode())<=100000:
                        (episode/file).write_text(code)
                        changed.add(file)
                        text="Saved "+file
                        if not best and set(core_files).issubset(changed):
                            text+="\n"+await measure()
                    else:
                        text=("Edit requires string old_string and new_string, with old_string matching exactly once."
                              if name=="Edit" else "Write a complete source file as string content.")
                elif name=="SubmitProject" and all(isinstance(args.get(k),str) and 15<len(args[k].encode())<=100000 for k in ("host","device")):
                    for n,k in zip(core_files,("host","device")):
                        (episode/n).write_text(args[k])
                        changed.add(n)
                    text=await measure()
                elif name=="CheckProject" or (name=="Bash" and is_evaluator_command(args.get("command",""))):
                    text=await measure()
                elif name=="Bash":
                    text="Use Read for project files or Skill by name. The available Polar command is "+evaluator_command
                elif name=="Finish" and best is not None:
                    if history[-1]["task_complete"]:
                        done=True
                        text="Best submission selected for independent judgment."
                    else:
                        text="Use the native diagnostics to "+history[-1]["next_step"]+" the source and measure again."
                answers.append({"type":"tool_result","tool_use_id":b["id"],"content":text})
                if done or (history and history[-1]["task_complete"]):
                    done=True
                    break
            if trajectory_exhausted(body):
                # Retain complete tool actions above, but do not request another
                # completion after the gateway has exhausted its token budget.
                stop_reason="token_limit"
                break
            if done:
                if reward_signal is not None:
                    stop_reason="qualification_reward_signal"
                elif qualification_source is not None and best[1].accuracy:
                    stop_reason="qualification_correct"
                elif best[1].accuracy and (best[1].extra_info.get("speedup_vs_torch") or 0)>=1.1:
                    stop_reason="performance_target"
                else:
                    stop_reason="optimization_budget" if best[1].accuracy else "generation_budget"
                break
            messages.append({"role":"user","content":answers or "Use the project tools. Call CheckProject to measure your current files."})
    if best is None or (stop_reason in {"turn_limit","token_limit","request_token_limit"} and source_key() not in cache):
        # Include an edit made on the last turn in best-source selection.
        # The episode still ended at its original limit.
        await measure(terminal=True)
    truncated=stop_reason in {"turn_limit","token_limit","request_token_limit","generation_budget","optimization_budget"}
    termination={"stop_reason":stop_reason,"truncated":truncated,"turns":turn+1,
                 "task_complete":history[-1]["task_complete"]}
    (episode/"termination.json").write_text(json.dumps(termination))
    package, previous, _ = best
    judge_started = time.monotonic()
    final, final_record = await judge(queue,package,seed,"final")
    judge_seconds += time.monotonic() - judge_started
    final.finished=not truncated
    final.extra_info.update(termination)
    final.extra_info.update(episode=episode.name,session_id=session.session_id,best_source_archive=package.name,
                            skill_reads=reads,candidate_count=len(history),
                            distinct_candidates=len(cache),best_candidate_reward=previous.reward,
                            context_loading=context_loading, **task.metadata,
                            episode_seconds=time.monotonic()-started, judge_seconds=judge_seconds,
                            compile_ok=final_record.get("metrics", {}).get("ast_check_ok") is True and
                            final_record.get("metrics", {}).get("error_type") not in {"ascendc_compile_failed", "compile_failed"})
    if qualification_source is not None:
        final.extra_info.update(qualification_goal=qualification_goal, reward_signal=reward_signal)
        if qualification_goal == "reward_signal":
            final.extra_info["qualification_system_scope"] = "minimal_revision_v1"
    final_path = episode/"final.json"
    final_path.with_suffix(".new").write_text(json.dumps({"reward":final.reward,**final.extra_info},ensure_ascii=False))
    final_path.with_suffix(".new").replace(final_path)
    return final
