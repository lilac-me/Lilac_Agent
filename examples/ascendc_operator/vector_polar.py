"""Polar submission sandbox and typed device executor for the GELU kernel profile."""
import asyncio
import base64
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from polar.agent.base import BaseHarness
from polar.runtime.base import BaseRuntime
from polar.runtime.models import ExecInput, ExecResult


class SubmitVectorProgram(BaseHarness):
    def run_steps(self, instruction):
        data = instruction.encode()
        if len(data) > 8192:
            raise ValueError("GELU submission exceeds the source limit")
        encoded = base64.b64encode(data).decode()
        return [ExecInput(command=f"/usr/bin/printf '%s' '{encoded}' | /usr/bin/base64 -d > /work/candidate.ascpart")]


class VectorProgramRuntime(BaseRuntime):
    """Agent and fresh judge get separate private workspaces. Only the judge can lease an NPU."""

    @property
    def runtime_id(self):
        return self.session_id

    @property
    def can_disable_internet(self):
        return True

    async def start(self):
        self._temp = TemporaryDirectory(prefix="polar-gelu-")
        self.work = Path(self._temp.name)
        self.role = self.spec.kwargs["role"]
        if self.role not in ("agent", "judge"):
            raise ValueError("Unknown runtime role")
        rc, _, err = await self._run_local_command(*self._jail(), "/bin/sh", "-c",
            "test ! -e /dev/davinci0 && test ! -e /mlx_devbox && test ! -e /home/tiger && test ! -e /proc/1",
            timeout=15, capture=True)
        if rc:
            raise RuntimeError(f"GELU sandbox preflight failed: {err}")

    def _jail(self):
        return [os.environ["GELU_BWRAP"], "--unshare-all", "--die-with-parent", "--new-session",
                "--cap-drop", "ALL", "--clearenv", "--ro-bind", "/usr", "/usr", "--symlink", "usr/bin", "/bin",
                "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64", "--dev", "/dev",
                "--tmpfs", "/tmp", "--bind", str(self.work), "/work", "--chdir", "/work",
                "--setenv", "PATH", "/usr/bin:/bin", "--setenv", "HOME", "/tmp", "--",
                ]

    async def stop(self):
        if hasattr(self, "_temp"):
            self._temp.cleanup()
        self._destroyed = True

    async def upload_file(self, local_path, remote_path):
        if self.role != "judge" or remote_path != "/work/candidate.ascpart":
            raise ValueError("Only a source submission can be uploaded to the fresh judge")
        src = Path(local_path)
        if not src.is_file() or src.stat().st_size > 8192:
            raise ValueError("Missing or oversized GELU submission")
        (self.work / "candidate.ascpart").write_bytes(src.read_bytes())

    async def download_file(self, remote_path, local_path):
        allowed = {"/work/candidate.ascpart": "candidate.ascpart", "/work/judge_out/metrics.json": "metrics.json"}
        if remote_path not in allowed:
            raise FileNotFoundError(remote_path)
        source = self.work / allowed[remote_path]
        if not source.is_file() or source.is_symlink():
            raise FileNotFoundError(remote_path)
        Path(local_path).write_bytes(source.read_bytes())

    async def download_dir(self, remote_path, local_path):
        raise ValueError("This profile transfers single source and metrics files")

    async def upload_dir(self, local_path, remote_path):
        raise ValueError("This profile transfers single source and metrics files")

    async def exec(self, command, *, cwd=None, env=None, timeout_sec=None):
        if self.role == "agent":
            # Polar wraps agent commands with its in-sandbox process-group timeout.
            rc, out, err = await self._run_local_command(*self._jail(), "/bin/bash", "-c", command,
                timeout=min(20, timeout_sec or 20), capture=True)
            return ExecResult(return_code=rc, stdout=out, stderr=err)
        if self.role != "judge" or command != "evaluate-gelu-vector":
            raise ValueError("Unexpected operation for this runtime role")
        from .vector_build import validate
        candidate = self.work / "candidate.ascpart"
        try:
            validate(candidate.read_text())
        except ValueError as exc:
            metrics = {"success": False, "ast_check_ok": False, "correctness_ok": False,
                       "error_type": "ast_check_failed", "error": str(exc), "cases_passed": 0, "cases_total": 7}
        else:
            measured = self.artifacts_dir / "npu-judge"
            # This trusted executor rebuilds the validated source in a fresh no-network CPU
            # sandbox. Only the fixed launch ABI and bounded primitive sequence reach the NPU.
            limit = min(float(timeout_sec or 300), 300)
            with (self.artifacts_dir / "lease.log").open("wb") as log:
                proc = await asyncio.create_subprocess_exec("/bin/bash", os.environ["GELU_JUDGE_LAUNCHER"],
                    str(candidate), str(measured), "--seed", str(int(self.spec.kwargs["seed"])),
                    env={**os.environ, "ARTIFACTS_DIR": str(self.artifacts_dir)},
                    stdout=log, stderr=asyncio.subprocess.STDOUT)
                self._active_process = proc
                try:
                    rc = await asyncio.wait_for(proc.wait(), limit)
                finally:
                    if proc.returncode is None:
                        proc.terminate()
                        await proc.wait()
                    self._active_process = None
            if rc != 0:
                raise RuntimeError(f"Fresh device evaluation failed (exit {rc}); see {self.artifacts_dir / 'lease.log'}")
            report = json.loads((measured / "verdict.json").read_text())
            metrics = {**report["metrics"], "physical_card": report["physical_card"],
                       "binary_sha256": report["binary_sha256"], "source_sha256": report["source_sha256"]}
        (self.work / "metrics.json").write_text(json.dumps(metrics, allow_nan=False))
        return ExecResult(return_code=0, stdout="GELU measurement complete")
