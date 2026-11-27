"""Package selected Git-tracked skills for a run and read their documentation by name."""

import argparse
import json
import re
import shutil
import subprocess
import tarfile
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory, TemporaryFile

import yaml


def _relative(value):
    path = PurePosixPath(value)
    if path.is_absolute() or not path.parts or ".." in path.parts:
        raise ValueError("Expected a relative path inside the package")
    return path


def prepare_bundle(repo, revision, directories, output):
    """Export committed package contents, including nested references and templates."""
    git = ["git", "-C", str(repo), "--literal-pathspecs"]
    commit = subprocess.check_output([*git, "rev-parse", "--verify", "--end-of-options", revision + "^{commit}"],
                                     text=True).strip()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        bundle = Path(temp) / "bundle"
        bundle.mkdir()
        entries = {}
        for directory in directories:
            prefix = _relative(directory)
            with TemporaryFile() as archive:
                subprocess.run([*git, "archive", "--format=tar", commit, "--", str(prefix)],
                               stdout=archive, check=True)
                archive.seek(0)
                package = Path(temp) / "package"
                package.mkdir()
                with tarfile.open(fileobj=archive) as tar:
                    for member in tar:
                        path = _relative(member.name)
                        if member.isdir():
                            continue
                        if not member.isfile():
                            raise ValueError(f"Expected a tracked regular file at {path}")
                        dest = package / path.relative_to(prefix)
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        with tar.extractfile(member) as source, dest.open("xb") as target:
                            shutil.copyfileobj(source, target)
                        dest.chmod(0o755 if member.mode & 0o111 else 0o644)
                lines = (package / "SKILL.md").read_text().splitlines()
                if not lines or lines[0].strip() != "---":
                    raise ValueError(f"Missing SKILL.md frontmatter in {directory}")
                meta = yaml.safe_load("\n".join(lines[1:lines.index("---", 1)]))
                name, description = meta["name"], meta["description"]
                if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", name) or name in entries:
                    raise ValueError(f"Invalid or duplicate skill name {name}")
                if not isinstance(description, str) or not description.strip():
                    raise ValueError(f"Missing description for {name}")
                entries[name] = {"source": str(prefix), "description": " ".join(description.split())}
                package.rename(bundle / name)
        if not entries:
            raise ValueError("Select at least one skill directory")
        manifest = {"commit": commit, "skills": entries}
        (bundle / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
        bundle.rename(output)


class SkillBundle:
    def __init__(self, path):
        self.root = Path(path).resolve(strict=True)
        manifest = json.loads((self.root / "manifest.json").read_text())
        self.commit = manifest["commit"]
        self.skills = manifest["skills"]

    def read(self, skill, path="SKILL.md", offset=0):
        """Return one page of Markdown from a selected skill, with its continuation offset."""
        if not isinstance(skill, str) or skill not in self.skills:
            raise ValueError("Unknown skill")
        if not isinstance(path, str) or not isinstance(offset, int) or isinstance(offset, bool) or offset < 0:
            raise ValueError("Expected a relative Markdown path and nonnegative character offset")
        directory = self.root / skill
        target = (directory / _relative(path)).resolve()
        if not target.is_relative_to(directory) or target.suffix.lower() != ".md" or not target.is_file():
            raise ValueError("Unknown Markdown document in the selected skill")
        text = target.read_text(encoding="utf-8")
        end = min(len(text), offset + 1000)
        return {"text": text[offset:end], "next_offset": end if end < len(text) else None}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("directories", nargs="+", help="Repository-relative directories containing SKILL.md")
    args = parser.parse_args()
    prepare_bundle(args.repo, args.revision, args.directories, args.output)
