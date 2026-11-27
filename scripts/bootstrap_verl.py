#!/usr/bin/env python3
"""Restore the exact tested verl checkout without vendoring upstream source."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def git(path, *args):
    return subprocess.check_output(["git", "-C", str(path), *args], text=True).strip()


def verify(target, lock):
    if target.is_symlink() or git(target, "rev-parse", "--show-toplevel") != str(target.resolve()):
        raise ValueError("Expected an independent verl checkout, not a symlink or parent repository")
    if git(target, "rev-parse", "HEAD") != lock["commit"]:
        raise ValueError("verl HEAD differs from upstream.lock.json; existing checkout was not changed")
    changed = set(git(target, "diff", "--name-only", "HEAD").splitlines())
    added = set(git(target, "ls-files", "--others", "--exclude-standard").splitlines())
    if changed != set(lock["modified"]) or added != set(lock["added"]):
        raise ValueError("verl changes differ from the tested patch; existing checkout was not changed")
    for name, digest in lock["files_sha256"].items():
        if hashlib.sha256((target / name).read_bytes()).hexdigest() != digest:
            raise ValueError("verl file differs from the tested patch: " + name)


def bootstrap(root=ROOT, *, target=None, source=None, check=False):
    root = Path(root).resolve()
    target = Path(target).absolute() if target else root / "verl"
    lock = json.loads((root / "upstream.lock.json").read_text())["verl"]
    patch = root / lock["patch"]
    if hashlib.sha256(patch.read_bytes()).hexdigest() != lock["patch_sha256"]:
        raise ValueError("verl patch digest differs from upstream.lock.json")
    if target.exists() or target.is_symlink():
        verify(target, lock)
    elif check:
        raise ValueError("verl is missing; run scripts/bootstrap_verl.py first")
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".verl-bootstrap-", dir=target.parent) as temporary:
            staging = Path(temporary) / "verl"
            staging.mkdir()
            git(staging, "init", "-q")
            git(staging, "remote", "add", "origin", source or lock["url"])
            git(staging, "fetch", "--depth=1", "origin", lock["commit"])
            git(staging, "checkout", "-q", "--detach", "FETCH_HEAD")
            git(staging, "apply", "--check", str(patch))
            git(staging, "apply", str(patch))
            verify(staging, lock)
            staging.rename(target)
    return {"path": str(target), "commit": lock["commit"], "patch_sha256": lock["patch_sha256"], "verified": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", help="Optional local Git mirror for offline setup; the locked SHA is still required")
    parser.add_argument("--check", action="store_true", help="Verify only; do not fetch or modify files")
    args = parser.parse_args()
    try:
        print(json.dumps(bootstrap(source=args.source, check=args.check), indent=2))
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        parser.exit(1, str(exc) + "\n")


if __name__ == "__main__":
    main()
