import json
import subprocess
from types import SimpleNamespace

import httpx
import pytest

from examples.ascendc_operator import iterative_gelu as runner
from examples.ascendc_operator import vector_build
from uni_agent.tasks.base import TaskResult


@pytest.mark.parametrize(("message", "expected"), [
    ("no matching function for call", vector_build.CandidateCompileError),
    ("'stdint.h' file not found", subprocess.CalledProcessError),
])
def test_only_source_compiler_errors_are_returned_to_the_model(tmp_path, monkeypatch, message, expected):
    src = tmp_path / "src"
    src.write_text("AscendC::Muls(y,x,0.5f,n);")
    output = tmp_path / "build"
    monkeypatch.setattr(vector_build.shutil, "which", lambda _: "/fake/bwrap")
    def compiler(args, *, stdout, **_):
        lines = (output / "gelu.asc").read_text().splitlines()
        n = next(i for i, line in enumerate(lines, 1) if "AscendC::Muls(y, x" in line)
        stdout.write(f"/src/gelu.asc:{n}:8: error: {message}\n")
        return subprocess.CompletedProcess(args, 1)
    monkeypatch.setattr(vector_build.subprocess, "run", compiler)
    with pytest.raises(expected):
        vector_build.build(src, output)


@pytest.mark.asyncio
async def test_feedback_revision_best_and_independent_terminal_score(tmp_path, monkeypatch):
    monkeypatch.setenv("UNI_AGENT_SKILL_BUNDLE", str(tmp_path))
    monkeypatch.setenv("GELU_VERDICT_DIR", str(tmp_path))
    monkeypatch.setenv("GELU_EPISODES_DIR", str(tmp_path / "episodes"))
    monkeypatch.setattr(runner, "OPTIMIZATION_LIMIT", 1)
    monkeypatch.setattr(runner, "SkillBundle", lambda path: SimpleNamespace(commit="abc", skills={}))
    kernels = ["invalid", "AscendC::Muls(y,x,1.0f,n);", "AscendC::Muls(y,x,0.5f,n);"]
    scores = [0, .95, .91, .94]
    checked = []
    async def submit(source, seed, **meta):
        checked.append((source, seed, meta))
        idx = len(checked)-1
        return TaskResult(reward=scores[idx], accuracy=float(idx != 0), finished=True,
                          extra_info={"source_sha256": source, "polar_task_id": str(idx)})
    monkeypatch.setattr(runner, "submit", submit)
    monkeypatch.setattr(runner, "measurement", lambda r, *_: {"reward": r.reward, "speedup_vs_torch": .9,
                                                              "diagnostic": "diagnostic from the judge"})
    turn = 0
    def model(req):
        nonlocal turn
        messages = json.loads(req.content)["messages"]
        if turn:
            feedback = json.loads(messages[-1]["content"][0]["content"])
            assert feedback["diagnostic"] == "diagnostic from the judge"
            assert feedback["reward"] == scores[turn-1]
        source = kernels[turn]
        turn += 1
        return httpx.Response(200, json={"content": [{"type":"tool_use", "name":"check_gelu",
                                                      "id":str(turn), "input":{"source":source}}]})
    client = httpx.AsyncClient
    monkeypatch.setattr(runner.httpx, "AsyncClient", lambda **kw: client(transport=httpx.MockTransport(model), **kw))
    result = await runner.run_episode(session=SimpleNamespace(session_id="s",base_url="http://gw"),
                                      raw_prompt=[{"role":"user","content":"GELU"}],
                                      tools_kwargs={"gelu":{"seed":7}}, model_name="test")
    assert [x[0] for x in checked] == kernels + [kernels[1]]
    assert [x[2]["phase"] for x in checked] == ["candidate"]*3 + ["final"]
    assert result.reward == .94 and result.extra_info["best_candidate_reward"] == .95
    folder, = (tmp_path / "episodes").iterdir()
    assert (folder / "best.ascpart").read_text() == kernels[1]
    assert json.loads((folder / "final.json").read_text())["judge"]["best_attempt"] == 2
