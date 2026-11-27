import asyncio
import json
import tarfile
import pytest
from types import SimpleNamespace

from examples.ascendc_operator import managed_project as managed
from uni_agent.tasks.base import TaskResult


@pytest.mark.parametrize("turns,expected", [(5,"performance_target"),(4,"turn_limit"),(3,"turn_limit"),(5,"token_limit")])
@pytest.mark.parametrize("context_loading", ["inline", "tools"])
def test_cannbot_tools_and_independent_best_source(tmp_path, monkeypatch, turns, expected, context_loading):
    monkeypatch.setattr(managed,"MAX_TURNS",turns)
    stage=tmp_path/"staging"
    files = {managed.HOST:"Original host placeholder",managed.DEVICE:"Original device placeholder",
             "CLAUDE.md":"Official generator role","input/Gelu.py":"def gelu(x): return x",
             "input/Gelu.json":"{}",".claude/skills/tilelang2ascend-translator/SKILL.md":"Translator workflow"}
    for name,text in files.items():
        path=stage/name
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(text)
    (tmp_path/"manifest.json").write_text(json.dumps({"project_skills":["tilelang2ascend-translator"]}))
    monkeypatch.setenv("UNI_AGENT_T2A_RUN",str(tmp_path))
    monkeypatch.setenv("UNI_AGENT_T2A_JUDGE_QUEUE",str(tmp_path/"queue"))
    monkeypatch.setenv("UNI_AGENT_T2A_CONTEXT_LOADING",context_loading)
    host="test host placeholder authored by the simulated policy"
    device="test device placeholder authored by the simulated policy"
    edited=device+" with revision"
    invocation="output_dir=Gelu/ evidence=judge_out/metrics_error.log"
    actions=iter([("Skill",{"skill":"tilelang2ascend-translator","args":invocation}),("Write",{"file_path": managed.HOST,"content":host}),
                  ("Write",{"file_path":managed.DEVICE,"content":device}),
                  ("Edit",{"file_path":managed.DEVICE,"old_string":device,"new_string":edited}),
                  ("Bash",{"command":managed.EVAL_COMMAND})])
    replies=[]
    class Client:
        def __init__(self,**_): pass
        async def __aenter__(self): return self
        async def __aexit__(self,*_): pass
        async def post(self,url,json):
            assert url=="http://gateway/messages"
            assert json["system"]=="Official generator role"
            tool,args=next(actions)
            assert tool in {t["name"] for t in json["tools"]}
            last=json["messages"][-1]["content"]
            if tool == "Skill":
                assert ("Translator workflow" in last) == (context_loading == "inline")
                assert ("Original host placeholder" in last) == (context_loading == "inline")
                assert managed.HOST in last and managed.DEVICE in last
            if isinstance(last,list): replies.extend(r["content"] for r in last)
            content=[{"type":"tool_use","id":"test-call","name":tool,"input":args}]
            return SimpleNamespace(raise_for_status=lambda:None,json=lambda:{"content":content,
                "stop_reason":"max_tokens" if tool=="Bash" and expected=="token_limit" else "tool_use"})
    monkeypatch.setattr(managed.httpx,"AsyncClient",Client)
    calls=[]
    async def check(queue,package,seed,phase):
        with tarfile.open(package) as arc:
            assert arc.extractfile(managed.HOST).read().decode()==host
            body=arc.extractfile(managed.DEVICE).read().decode()
        calls.append((phase,body))
        ok=body==edited
        score=0.98 if ok else 0.04
        ctx={"candidate_sha256":"a"*64,"error_type":None if ok else "correctness_failed",
             "cases_passed":7 if ok else 1,"cases_total":7,"speedup_vs_torch":1.2 if ok else None}
        return TaskResult(reward=score,accuracy=ok,finished=True,extra_info=ctx),{
            "job_id":str(len(calls)),"metrics":{},"diagnostics":"device diagnostic",
            "native_compiler_log":"error: overload mismatch\nnote: instantiated for test type",
            "polar_skill_feedback":{"guidance":"调用 Skill ascendc-precision-debug","skills":["ascendc-precision-debug"]}}
    monkeypatch.setattr(managed,"judge",check)
    result=asyncio.run(managed.run_episode(session=SimpleNamespace(session_id="session",base_url="http://gateway"),
                                     raw_prompt=[{"role":"user","content":"Generate GELU"}],model_name="fixture",
                                     tools_kwargs={"task":{"metadata":{"gelu_seed":22000}}}))
    assert calls==([("candidate",device),("candidate",edited),("final",edited)] if turns>=4 else [("candidate",device),("final",device)])
    assert any("Translator workflow" in r and invocation in r for r in replies)
    if turns==5:
        assert any("device diagnostic" in r and "ascendc-precision-debug" in r for r in replies)
    assert result.finished==(expected=="performance_target")
    assert result.extra_info["truncated"]==(expected!="performance_target")
    assert result.extra_info["stop_reason"]==expected
    assert result.extra_info["skill_reads"]==["tilelang2ascend-translator"]
    work = tmp_path/"managed-episodes"/result.extra_info["episode"]
    assert "note: instantiated for test type" in (work/"feedback-01-native-metrics_error.log").read_text()


def test_only_fixed_polar_command_is_routed():
    assert managed.is_evaluator_command(managed.EVAL_COMMAND)
    assert managed.is_evaluator_command(managed.EVAL_COMMAND+" --incremental")
    assert not managed.is_evaluator_command("cat README.md")
    assert not managed.is_evaluator_command(managed.EVAL_COMMAND+" | head")


@pytest.mark.parametrize("bad_input", ["missing_new_string", "null_new_string", "non_object"])
def test_malformed_edit_at_token_limit_keeps_best_and_finishes_judgment(tmp_path, monkeypatch, bad_input):
    stage=tmp_path/"staging"
    files={managed.HOST:"Original host placeholder", managed.DEVICE:"Original device placeholder",
           "CLAUDE.md":"role", "input/Gelu.py":"reference", "input/Gelu.json":"{}",
           ".claude/skills/tilelang2ascend-translator/SKILL.md":"translator"}
    for name,text in files.items():
        path=stage/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text(text)
    monkeypatch.setenv("UNI_AGENT_T2A_RUN",str(tmp_path))
    monkeypatch.setenv("UNI_AGENT_T2A_JUDGE_QUEUE",str(tmp_path/"queue"))
    monkeypatch.setenv("UNI_AGENT_T2A_CONTEXT_LOADING","inline")
    host="host source authored by the policy fixture"
    device="device source authored by the policy fixture"
    invalid={"file_path":managed.DEVICE,"old_string":device}
    if bad_input=="null_new_string": invalid["new_string"]=None
    if bad_input=="non_object": invalid=["partial tool arguments"]
    actions=iter([("Write",{"file_path":managed.HOST,"content":host}),
                  ("Write",{"file_path":managed.DEVICE,"content":device}),("Edit",invalid)])
    class Client:
        def __init__(self,**_):pass
        async def __aenter__(self):return self
        async def __aexit__(self,*_):pass
        async def post(self,url,json):
            name,args=next(actions)
            return SimpleNamespace(raise_for_status=lambda:None,json=lambda:{
                "content":[{"type":"tool_use","id":"call","name":name,"input":args}],
                "stop_reason":"max_tokens" if name=="Edit" else "tool_use"})
    monkeypatch.setattr(managed.httpx,"AsyncClient",Client)
    calls=[]
    async def judge(queue,package,seed,phase):
        with tarfile.open(package) as arc:
            assert arc.extractfile(managed.DEVICE).read().decode()==device
        calls.append(phase)
        ctx={"candidate_sha256":"a"*64,"cases_passed":7,"cases_total":7,
             "speedup_vs_torch":.7,"error_type":None}
        return TaskResult(reward=.93,accuracy=True,finished=True,extra_info=ctx),{
            "job_id":str(len(calls)),"metrics":{},"polar_skill_feedback":{"skills":[],"guidance":"optimize"}}
    monkeypatch.setattr(managed,"judge",judge)
    result=asyncio.run(managed.run_episode(session=SimpleNamespace(session_id="session",base_url="http://gateway"),
        raw_prompt=[{"role":"user","content":"Generate GELU"}],model_name="fixture",
        tools_kwargs={"task":{"metadata":{"gelu_seed":22000}}}))
    assert calls==["candidate","final"]
    assert result.reward==.93 and result.finished is False
    assert result.extra_info["truncated"] is True and result.extra_info["stop_reason"]=="token_limit"
    episode=tmp_path/"managed-episodes"/result.extra_info["episode"]
    assert (episode/managed.DEVICE).read_text()==device
    assert json.loads((episode/"session.json").read_text())["runner_revision"]==managed.RUNNER_REVISION


@pytest.mark.parametrize("cached", [False, True, "mismatched"])
def test_reward_signal_qualification_stops_after_partial_device_success(tmp_path, monkeypatch, cached):
    stage=tmp_path/"staging"
    route=["ops-precision-standard","ascendc-precision-debug","tilelang2ascend-precision-tuning"]
    files={managed.HOST:"original host implementation", managed.DEVICE:"original device implementation",
           "CLAUDE.md":"role", "input/Gelu.py":"reference", "input/Gelu.json":"{}",
           ".claude/skills/tilelang2ascend-translator/SKILL.md":"translator",
           **{f".claude/skills/{s}/SKILL.md":"workflow" for s in route}}
    for name,text in files.items():
        path=stage/name
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(text)
    monkeypatch.setenv("UNI_AGENT_T2A_RUN",str(tmp_path))
    monkeypatch.setenv("UNI_AGENT_T2A_JUDGE_QUEUE",str(tmp_path/"queue"))
    actions=iter([*(('Skill',{'skill':s}) for s in route[:2]),
                  ('Edit',{'file_path':managed.DEVICE,'old_string':files[managed.DEVICE],
                           'new_string':'revised device implementation'}),('CheckProject',{})])
    class Client:
        def __init__(self,**_): pass
        async def __aenter__(self): return self
        async def __aexit__(self,*_): pass
        async def post(self,url,json):
            assert "Acceptance-run scope:" in json["system"]
            assert "call CheckProject immediately" in json["system"]
            name,args=next(actions)
            return SimpleNamespace(raise_for_status=lambda:None,json=lambda:{'content':[
                {'type':'tool_use','id':'call','name':name,'input':args}]})
    monkeypatch.setattr(managed.httpx,"AsyncClient",Client)
    calls=[]
    async def judge(queue,package,seed,phase):
        with tarfile.open(package) as archive:
            revised=archive.extractfile(managed.DEVICE).read().decode().startswith('revised')
        calls.append((phase,revised))
        ctx={'candidate_sha256':('b' if revised else 'a')*64,'error_type':'correctness_failed',
             'cases_passed':5 if revised else 0,'cases_total':7,'speedup_vs_torch':None}
        result=TaskResult(reward=0.08 if revised else 0.03,accuracy=0,finished=True,extra_info=ctx)
        record={'job_id':str(len(calls)),'metrics':{},'polar_skill_feedback':{
            'guidance':'D类 precision','skills':route}}
        return result,record
    monkeypatch.setattr(managed,'judge',judge)
    previous=None
    if cached:
        previous=tmp_path/'previous-judge'
        previous.mkdir()
        if cached=='mismatched':
            (stage/managed.DEVICE).write_text('a different previously measured program')
        managed.pack(stage,stage,previous/'Gelu_impl.tar.gz')
        (stage/managed.DEVICE).write_text(files[managed.DEVICE])
        (previous/'result.json').write_text(json.dumps({'job_id':'previous-job','metrics':{},'polar_skill_feedback':{
            'guidance':'D类 precision','skills':route}}))
        def convert(record,job_id,candidate_sha256,seed):
            assert job_id=='previous-job' and seed==23491
            assert candidate_sha256==managed.hashlib.sha256((previous/'Gelu_impl.tar.gz').read_bytes()).hexdigest()
            return TaskResult(reward=0.03,accuracy=0,finished=True,extra_info={
                'candidate_sha256':candidate_sha256,'cases_passed':0,'cases_total':7,
                'error_type':'correctness_failed','speedup_vs_torch':None})
        monkeypatch.setattr(managed,'managed_judge_result',convert)
    call=managed.run_episode(session=SimpleNamespace(session_id='s',base_url='http://gateway'),
        raw_prompt=[{'role':'user','content':'repair'}],tools_kwargs={'task':{'metadata':{'gelu_seed':23491}}},
        model_name='fixture',qualification_source=stage,qualification_goal='reward_signal',
        qualification_initial_judgment=previous)
    if cached=='mismatched':
        with pytest.raises(ValueError,match='same complete initial project'):
            asyncio.run(call)
        assert calls==[]
        return
    result=asyncio.run(call)
    assert calls==([('candidate',False)] if not cached else [])+[('candidate',True),('final',True)]
    assert result.reward==0.08 and result.accuracy==0
    assert result.finished and result.extra_info['stop_reason']=='qualification_reward_signal'
    assert result.extra_info['reward_signal']['cases_passed']==5


def test_workspace_reference_lookup(tmp_path):
    stage=tmp_path/"stage"
    name=".claude/workflows/templates/design.md"
    page=stage/name
    page.parent.mkdir(parents=True)
    page.write_text("Precision evidence: Mul(x)")
    assert name in managed.search_files(stage,tmp_path,"Glob",{"pattern":"*.md","path":".claude/workflows/templates"})
    assert name in managed.search_files(stage,tmp_path,"Grep",{"pattern":"precision","path":"/opt/workspace/agent_workdir/.claude/workflows"})
    for pattern in (r"Mul\(", "Mul("):
        assert name in managed.search_files(stage,tmp_path,"Grep",{"pattern":pattern,"path":".claude/workflows"})
    assert "Choose" in managed.search_files(stage,tmp_path,"Grep",{"pattern":"x","path":"Gelu/../private"})


def test_mounted_sdk_reference(tmp_path):
    root = tmp_path / managed.sdk_reference.MOUNT
    page = root / "docs/api/数学计算/Erf接口/Erf.md"
    page.parent.mkdir(parents=True)
    page.write_text("Official API entry for Erf")
    impl = root / "impl/adv_api/gelu_impl.h"
    impl.parent.mkdir(parents=True)
    impl.write_text("Official SDK implementation: Mul(x)")
    for mount in ("/opt/asc-devkit", "$ASC_DEVKIT_DIR", managed.sdk_reference.MOUNT):
        assert managed.read_file(tmp_path, tmp_path, mount + "/docs/zh/api/Erf.md") == page.read_text()
    scope = "/opt/asc-devkit/docs/zh/api"
    expected = "/opt/asc-devkit/docs/api/数学计算/Erf接口/Erf.md"
    assert managed.sdk_reference.search(tmp_path, "Glob", "**/Erf.md", scope) == expected
    assert expected in managed.sdk_reference.search(tmp_path, "Grep", "official api", scope)
    assert "gelu_impl.h" in managed.sdk_reference.search(tmp_path, "Glob", "**/*gelu*.h", "/opt/asc-devkit/impl")
    assert "gelu_impl.h" in managed.sdk_reference.search(tmp_path, "Grep", r"Mul\(", "/opt/asc-devkit/impl")
    assert managed.read_file(tmp_path, tmp_path, "/opt/asc-devkit/impl/adv_api/gelu_impl.h")==impl.read_text()
    alias = managed.sdk_reference.IMPLEMENTATION_ALIAS
    assert managed.read_file(tmp_path, tmp_path, alias + "/adv_api/gelu_impl.h") == impl.read_text()
    for path in (".", managed.BASE.rstrip("/")):
        found = managed.search_files(tmp_path, tmp_path, "Glob", {"pattern":alias+"/**/*gelu*", "path":path})
        assert "/opt/asc-devkit/impl/adv_api/gelu_impl.h" in found
        shallow = managed.search_files(tmp_path, tmp_path, "Glob", {"pattern":alias+"/*", "path":path})
        assert "adv_api/gelu_impl.h" not in shallow
    query = {"pattern":"**/gelu_impl.h","path":alias}
    assert "/opt/asc-devkit/impl/adv_api/gelu_impl.h" in managed.search_files(tmp_path,tmp_path,"Glob",query)
    assert "Choose" in managed.read_file(tmp_path, tmp_path, "/opt/asc-devkit/docs/api/../../private.md")
    assert "Choose" in managed.sdk_reference.search(tmp_path, "Glob", "*.md", "/etc")
    (root / "docs/api/escape.md").symlink_to(tmp_path / "private.md")
    assert "Choose" in managed.read_file(tmp_path, tmp_path, scope + "/escape.md")


def test_native_read_page_includes_line_numbers_beyond_legacy_text_limit(tmp_path):
    text="padding "*24+"\n"
    for name in ("input/Gelu.py",managed.sdk_reference.MOUNT+"/impl/sample.h"):
        path=tmp_path/name
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(text*249+"reached\nend\n")
        assert managed.read_file(tmp_path,tmp_path,name,{"offset":250,"limit":2})=="250\treached\n251\tend"
        assert managed.read_file(tmp_path,tmp_path,name,{"offset":0,"limit":1})=="1\t"+text.rstrip("\n")
        assert managed.read_file(tmp_path,tmp_path,name,{"limit":0}).startswith("Use a nonnegative")


def test_native_grep_modes_and_context(tmp_path):
    reference = ".claude/skills/example/references/precision.md"
    text = "intro\n" + "\n".join("Cast<float> example " + str(i) for i in range(7)) + "\nend"
    page = tmp_path / reference
    page.parent.mkdir(parents=True)
    page.write_text(text)
    sdk_file = tmp_path / managed.sdk_reference.MOUNT / "include/precision.h"
    sdk_file.parent.mkdir(parents=True)
    sdk_file.write_text("intro\nCast<float> example\nend")
    def search(**args):
        return managed.search_files(tmp_path, tmp_path, "Grep", args).splitlines()

    assert len(search(pattern="Cast<", path=reference, output_mode="content", head_limit=40)) == 7
    assert len(search(pattern="Cast<", path=reference)) == 2
    assert search(pattern="cast<", path=reference, output_mode="content") == ["No matching workspace file. Use Read on the parent directory."]
    matching = search(pattern="cast<", path=".claude", output_mode="files_with_matches", **{"-i":True})
    assert set(matching) == {reference, "/opt/asc-devkit/include/precision.h"}
    assert len(search(pattern="Cast<", path="/opt/asc-devkit", output_mode="content", **{"-C":1})) == 3
    assert len(search(pattern="Cast<", path=reference, output_mode="content", head_limit=3, **{"-C":1})) == 3
    assert search(pattern="x", path=".", head_limit=-2)[0].startswith("Use head_limit")
