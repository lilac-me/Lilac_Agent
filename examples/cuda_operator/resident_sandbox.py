"""Fresh Linux namespaces on an already allocated, single-GPU judge pod.

The single-GPU platform pod supplies the PID boundary. Each invocation gets fresh
network/IPC/user/mount namespaces and a fresh writable workspace. The dedicated
execution UID is completely reaped before and after each invocation.
No host home, controller credentials, training files, or previous workspaces are
mounted. Namespace setup is mandatory: there is no unsandboxed fallback.
"""
from __future__ import annotations

import os
import ctypes
from pathlib import Path
import platform
import stat
import struct
import subprocess
import tempfile
import time


ENV_KEYS = {"UNI_AGENT_WORKLOAD_SEED", "UNI_AGENT_OP_NAME", "UNI_AGENT_TASK_SHA256",
            "POLAR_CANDIDATE_SHA256", "POLAR_EXPECTED_DEVICE"}
JUDGE_UID = 60001

LAUNCHER = '''import os,resource,sys
resource.setrlimit(resource.RLIMIT_NPROC,(256,256))
resource.setrlimit(resource.RLIMIT_FSIZE,(64*1024*1024,64*1024*1024))
resource.setrlimit(resource.RLIMIT_CORE,(0,0))
fd=os.open(sys.argv[1],os.O_RDONLY);os.set_inheritable(fd,True)
args=sys.argv[2:];args[args.index('--seccomp')+1]=str(fd)
os.execvp(args[0],args)
'''


def reap():
    """Kill only the dedicated judge UID inside this exclusive platform pod."""
    code = '''import os,signal,time
from pathlib import Path
for attempt in range(20):
 found=False
 for path in Path('/proc').iterdir():
  if not path.name.isdigit():continue
  fd=None
  try:
   fd=os.pidfd_open(int(path.name))
   status=(path/'status').read_text()
   uid=next(line for line in status.splitlines() if line.startswith('Uid:')).split()[1:]
   if set(uid)=={'60001'}:
    state=next(line for line in status.splitlines() if line.startswith('State:'))
    if 'Z (zombie)' not in state:
     found=True;signal.pidfd_send_signal(fd,signal.SIGKILL)
  except (ProcessLookupError,FileNotFoundError):pass
  finally:
   if fd is not None:os.close(fd)
 if not found:break
 time.sleep(.1)
else:raise RuntimeError('Judge processes remain; do not reuse this slot')
'''
    subprocess.run(["sudo", "-n", "python3", "-c", code], check=True, timeout=10)


def seccomp_filter():
    """x86-64 BPF: prevent nested namespaces, host-process access and kernel APIs.

    clone3 returns ENOSYS so libc can fall back to flag-filtered clone for threads.
    The architecture check also excludes the x32 ABI, whose syscall IDs differ.
    """
    if platform.machine() != "x86_64":
        raise ValueError("Review syscall numbers for this architecture")
    code = [(0x20, 0, 0, 4), (0x15, 1, 0, 0xC000003E), (0x06, 0, 0, 0x80000000),
            (0x20, 0, 0, 0), (0x35, 0, 1, 0x40000000), (0x06, 0, 0, 0x00050001)]
    for syscall in (101, 155, 161, 165, 166, 175, 176, 246, 248, 249, 250, 272, 298, 303, 304, 308, 310, 311, 313, 321, 323):
        code += [(0x15, 0, 1, syscall), (0x06, 0, 0, 0x00050001)]
    code += [(0x15, 0, 1, 435), (0x06, 0, 0, 0x00050026),  # clone3: ENOSYS
             (0x15, 0, 4, 56), (0x20, 0, 0, 16),  # clone: flags, low 32 bits
             (0x45, 0, 1, 0x7E022000), (0x06, 0, 0, 0x00050001),
             (0x06, 0, 0, 0x7FFF0000), (0x06, 0, 0, 0x7FFF0000)]
    return b"".join(struct.pack("HBBI", *instruction) for instruction in code)


def command(workspace, runtime, environment, *, seccomp_path, program=None):
    workspace, runtime = Path(workspace).resolve(), Path(runtime).resolve()
    if not workspace.is_dir() or not runtime.is_dir() or workspace == runtime:
        raise ValueError("Distinct, existing workspace and immutable runtime required")
    if set(environment) - ENV_KEYS:
        raise ValueError("Unexpected sandbox environment variable")
    args = ["sudo", "-n", "-u", "#" + str(JUDGE_UID), "--", "python3", "-c", LAUNCHER, str(seccomp_path),
            "bwrap", "--unshare-user", "--unshare-net", "--unshare-ipc", "--unshare-uts",
            "--unshare-cgroup", "--seccomp", "3",
            "--die-with-parent", "--new-session", "--cap-drop", "ALL", "--clearenv"]
    for name in ("/usr", "/bin", "/sbin", "/lib", "/lib64", "/sys"):
        if Path(name).exists():
            args += ["--ro-bind", name, name]
    for name in ("/etc/ld.so.cache", "/etc/ld.so.conf", "/etc/ld.so.conf.d", "/etc/alternatives"):
        if Path(name).exists():
            args += ["--ro-bind", name, name]
    # Byted CUDA names threads through /proc/self/task/<tid>/comm. Keep the pod's
    # PID/proc view consistent. UID/userns/capability/ptrace boundaries prevent
    # reaching controller root/fd/environment; verify this in deployment probes.
    args += ["--bind", "/proc", "/proc"]
    args += ["--dev", "/dev", "--tmpfs", "/dev/shm", "--tmpfs", "/tmp", "--dir", "/home",
             "--ro-bind", str(runtime), "/runtime", "--bind", str(workspace), "/work",
             "--chdir", "/work"]
    devices = [p for p in Path("/dev").glob("nvidia*") if stat.S_ISCHR(p.stat().st_mode)]
    if not any(p.name.removeprefix("nvidia").isdigit() for p in devices):
        raise ValueError("No assigned NVIDIA device node")
    for device in sorted(devices):
        args += ["--dev-bind", str(device), str(device)]
    clean = {"PATH": "/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin",
             "HOME": "/work/home", "TMPDIR": "/tmp", "LANG": "C.UTF-8",
             "PYTHONPATH": "/runtime/deps:/runtime:/runtime/npu-kernelbench/src", "PYTHONNOUSERSITE": "1",
             "PYTHONDONTWRITEBYTECODE": "1", "PIP_NO_INDEX": "1", "PIP_DISABLE_PIP_VERSION_CHECK": "1",
             "OMP_NUM_THREADS": "2", "MAX_JOBS": "2", "TORCH_EXTENSIONS_DIR": "/work/extensions",
             "LD_LIBRARY_PATH": "/usr/local/cuda/lib64:/usr/local/lib", **environment}
    for key, value in sorted(clean.items()):
        args += ["--setenv", key, str(value)]
    return args + ["--", *(program or ["python3", "-m", "examples.cuda_operator.judge",
                                       "--op", environment["UNI_AGENT_OP_NAME"]])]


def run(workspace, runtime, environment, log, *, timeout=1500, cancelled=lambda: False,
        heartbeat=lambda: None, program=None):
    """Reap the execution UID even when candidate children detach themselves."""
    started = time.monotonic()
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(36, 1, 0, 0, 0) != 0:  # PR_SET_CHILD_SUBREAPER
        raise OSError(ctypes.get_errno(), "Cannot adopt detached judge children")
    reap()
    workspace = Path(workspace).resolve()
    workspace.chmod(0o755)
    subprocess.run(["sudo", "-n", "chown", "-hRP", f"{JUDGE_UID}:{JUDGE_UID}", "--", str(workspace)], check=True)
    filter_file = tempfile.NamedTemporaryFile(dir=Path(runtime).resolve().parent)
    filter_file.write(seccomp_filter())
    filter_file.flush()
    os.chmod(filter_file.name, 0o444)
    process = None
    reason = None
    try:
        process = subprocess.Popen(command(workspace, runtime, environment, seccomp_path=filter_file.name, program=program),
                                   stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True, umask=0o022)
        while process.poll() is None:
            heartbeat()
            if cancelled():
                reason = "cancelled"
            elif time.monotonic() - started > timeout:
                reason = "timeout"
            elif os.fstat(log.fileno()).st_size > 16 * 1024 * 1024:
                reason = "log_size_limit"
            if reason:
                subprocess.run(["sudo", "-n", "kill", "-KILL", "--", "-" + str(process.pid)], check=False, timeout=5)
                break
            time.sleep(0.5)
        process.wait(timeout=15)
    finally:
        try:
            if process is not None and process.poll() is None:
                subprocess.run(["sudo", "-n", "kill", "-KILL", "--", "-" + str(process.pid)], check=False, timeout=5)
                process.wait(timeout=15)
        finally:
            try:
                reap()
                while True:
                    try:
                        if os.waitpid(-1, os.WNOHANG)[0] == 0:
                            break
                    except ChildProcessError:
                        break
            finally:
                subprocess.run(["sudo", "-n", "chown", "-hRP", f"{os.getuid()}:{os.getgid()}", "--", str(workspace)], check=True)
                filter_file.close()
    return {"returncode": process.returncode, "reason": reason,
            "elapsed_seconds": time.monotonic() - started}
