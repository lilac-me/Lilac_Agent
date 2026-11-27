import json
import subprocess

import httpx
import pytest

from examples.ascendc_operator.vector_task import generate
from uni_agent.skills import SkillBundle, prepare_bundle


@pytest.fixture
def bundle(tmp_path):
    repo = tmp_path / "repo"
    skill = repo / "plugin/skills/example"
    (skill / "references").mkdir(parents=True)
    (skill / "SKILL.md").write_text("---\nname: example\ndescription: A test skill\n---\nSee references/check.md")
    ref = skill / "references/check.md"
    ref.write_text("first" + "x" * 995 + "second")
    git = ["git", "-C", str(repo)]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "add", "plugin"], check=True)
    subprocess.run([*git, "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
                    "commit", "-qm", "skill fixture"], check=True)
    ref.write_text("uncommitted change")
    target = tmp_path / "bundle"
    prepare_bundle(repo, "HEAD", ["plugin/skills/example"], target)
    return SkillBundle(target)


def test_committed_files_and_relative_references(bundle):
    doc = "references/check.md"
    assert bundle.read("example", doc)["next_offset"] == 1000
    assert bundle.read("example", doc, 1000) == {"text": "second", "next_offset": None}
    for path in ("../manifest.json", "/etc/passwd", "references/missing.md"):
        with pytest.raises(ValueError):
            bundle.read("example", path)
    with pytest.raises(ValueError):
        bundle.read("unselected")


@pytest.mark.asyncio
async def test_document_reaches_the_model_and_final_answer_is_submitted(bundle):
    def backend(request):
        body = json.loads(request.content)
        messages = body["messages"]
        if len(messages) == 1:
            assert body["tools"][0]["name"] == "read_skill"
            content = [{"type": "tool_use", "id": "r1", "name": "read_skill", "input": {"skill": "example"}}]
        else:
            assert messages[-1]["content"][0]["tool_use_id"] == "r1"
            assert "references/check.md" in messages[-1]["content"][0]["content"]
            content = [{"type": "text", "text": "AscendC::Muls(y,x,1.0f,n);"}]
        return httpx.Response(200, json={"content": content})

    async with httpx.AsyncClient(transport=httpx.MockTransport(backend)) as client:
        source, reads = await generate(client, "http://gateway/messages", "model", [{"role": "user", "content": "GELU"}], bundle)
    assert source == "AscendC::Muls(y,x,1.0f,n);" and reads == [{"skill": "example"}]
