"""Exercise dependency restoration through real local Git operations."""
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess

import pytest

spec = importlib.util.spec_from_file_location("bootstrap", Path(__file__).parents[1] / "scripts/bootstrap_verl.py")
bootstrap = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bootstrap)


@pytest.fixture
def source(tmp_path):
    upstream = tmp_path / "upstream"
    upstream.mkdir()
    bootstrap.git(upstream, "init", "-q")
    (upstream / "engine.py").write_text("base\n")
    (upstream / "unchanged.py").write_text("base\n")
    bootstrap.git(upstream, "add", ".")
    bootstrap.git(upstream, "-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-qm", "base")
    commit = bootstrap.git(upstream, "rev-parse", "HEAD")
    (upstream / "engine.py").write_text("patched\n")
    (upstream / "regression.py").write_text("regression\n")
    patch = subprocess.check_output(["git", "-C", str(upstream), "diff", "HEAD"])
    added = subprocess.run(["git", "-C", str(upstream), "diff", "--no-index", "/dev/null", "regression.py"], capture_output=True)
    assert added.returncode == 1
    patch += added.stdout
    root = tmp_path / "project"
    root.mkdir()
    (root / "verl.patch").write_bytes(patch)
    (root / "upstream.lock.json").write_text(json.dumps({"verl": {
        "url": str(upstream), "commit": commit, "patch": "verl.patch",
        "patch_sha256": hashlib.sha256(patch).hexdigest(), "modified": ["engine.py"], "added": ["regression.py"],
        "files_sha256": {name: hashlib.sha256((upstream / name).read_bytes()).hexdigest()
                         for name in ("engine.py", "regression.py")},
    }}))
    return root


def test_restore_is_idempotent_and_check_is_read_only(source):
    first = bootstrap.bootstrap(source)
    assert first["verified"] and (source / "verl/engine.py").read_text() == "patched\n"
    assert bootstrap.bootstrap(source, check=True) == first
    assert bootstrap.bootstrap(source) == first


@pytest.mark.parametrize("name", ["engine.py", "unchanged.py", "regression.py", "user.py"])
def test_refuses_to_overwrite_user_edits(source, name):
    bootstrap.bootstrap(source)
    path = source / "verl" / name
    path.write_text("user edit\n")
    with pytest.raises(ValueError):
        bootstrap.bootstrap(source)
    assert path.read_text() == "user edit\n"


def test_missing_checkout_or_changed_patch_does_not_fetch(source):
    with pytest.raises(ValueError, match="missing"):
        bootstrap.bootstrap(source, check=True)
    (source / "verl.patch").write_text("changed\n")
    with pytest.raises(ValueError, match="digest"):
        bootstrap.bootstrap(source)
    assert not (source / "verl").exists()
