import subprocess

import pytest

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
