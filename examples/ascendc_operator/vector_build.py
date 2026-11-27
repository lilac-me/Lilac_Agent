"""Build only validated vector operations with a fixed AscendC I/O and launch ABI."""
import argparse
import math
import re
import shutil
import subprocess
from pathlib import Path

REGISTER = {"x", "y", "t0", "t1", "t2", "t3"}
SCALAR = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?[fF]?")
CALL = re.compile(r"AscendC::(Muls|Adds|Add|Mul|Erf)(?:<float>)?\s*\(([^();]+)\)\s*;")


def validate(text):
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines[0] not in {"```", "```cpp", "```c++"} or lines[-1] != "```":
            raise ValueError("Unsupported Markdown fence")
        text = "\n".join(lines[1:-1])
    statements = [s.strip() for s in text.splitlines() if s.strip()]
    if not 1 <= len(statements) <= 16:
        raise ValueError("Expected 1–16 statements")
    initialized = {"x"}
    code = []
    for statement in statements:
        match = CALL.fullmatch(statement)
        if not match:
            raise ValueError(f"Outside the vector kernel grammar: {statement[:90]}")
        op, arguments = match.groups()
        args = [a.strip() for a in arguments.split(",")]
        if len(args) != (3 if op == "Erf" else 4) or args[-1] != "n":
            raise ValueError("Wrong intrinsic signature")
        dst, src = args[:2]
        if dst not in REGISTER - {"x"} or src not in initialized:
            raise ValueError("Uninitialized register or write to input")
        if op == "Erf":
            if dst == src:
                raise ValueError("Erf requires separate input and output")
            args = [dst, src, "erfWorkspace.Get<uint8_t>()", "n"]
        elif op in {"Add", "Mul"}:
            if args[2] not in initialized:
                raise ValueError("Uninitialized right operand")
        else:
            if not SCALAR.fullmatch(args[2]):
                raise ValueError("Expected a finite numeric literal")
            value = float(args[2].rstrip("fF"))
            if not math.isfinite(value) or abs(value) > 1000:
                raise ValueError("Scalar outside supported range")
            args[2] = f"static_cast<float>({value!r})"
        initialized.add(dst)
        code.extend([f"AscendC::{op}({', '.join(args)});", "AscendC::PipeBarrier<PIPE_V>();"])
    if "y" not in initialized:
        raise ValueError("Candidate did not set the result")
    return "\n        ".join(code)


class CandidateCompileError(ValueError):
    """The compiler attributed an error to a generated intrinsic call."""


def build(candidate, output):
    source = Path(__file__).with_name("vector_device.asc.in").read_text()
    body = validate(candidate.read_text())
    output.mkdir(mode=0o700, exist_ok=False, parents=True)
    generated = output / "gelu.asc"
    generated.write_text(source.replace("/* GENERATED_ASCENDC_BODY */", body))
    cann = Path("/usr/local/Ascend/cann-9.1.0/x86_64-linux")
    # Each build sees a private workspace, system toolchain, no worker home,
    # no shared volume, no accelerator device, and its own network/PID namespaces.
    bwrap = shutil.which("bwrap")
    if bwrap is None:
        raise RuntimeError("Bubblewrap is required to compile the vector source")
    jail = [bwrap, "--unshare-all", "--die-with-parent", "--new-session",
            "--cap-drop", "ALL", "--clearenv", "--ro-bind", "/usr", "/usr", "--symlink", "usr/bin", "/bin",
            "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64", "--dev", "/dev", "--tmpfs", "/tmp",
            "--dir", "/etc", "--ro-bind", "/etc/ld.so.cache", "/etc/ld.so.cache",
            "--dir", "/src", "--ro-bind", str(generated), "/src/gelu.asc", "--bind", str(output), "/build",
            "--setenv", "HOME", "/tmp", "--setenv", "PATH", f"{cann}/bin:/usr/local/bin:/usr/bin:/bin",
            "--setenv", "ASCEND_HOME_PATH", str(cann.parent), "--setenv", "TMPDIR", "/tmp",
            "--setenv", "LD_LIBRARY_PATH", f"{cann}/lib64:{cann}/compiler/lib64", "--chdir", "/build"]
    compile_cmd = [str(cann / "bin/bisheng"), "-std=c++17", "-shared", "-fPIC", "-O2",
                   "--npu-arch=dav-2201", "-I" + str(cann / "asc/include"), "/src/gelu.asc",
                   "-L" + str(cann / "lib64"), "-lascendcl", "-o", "/build/gelu.so"]
    marker = "/* GENERATED_ASCENDC_BODY */"
    first = source[:source.index(marker)].count("\n") + 1
    with (output / "compile.log").open("w") as log:
        proc = subprocess.run([*jail, "--", *compile_cmd], stdout=log, stderr=subprocess.STDOUT, timeout=240)
    if proc.returncode:
        errors = re.findall(r"/src/gelu\.asc:(\d+):\d+: (?:fatal )?error: ([^\n]+)",
                            (output / "compile.log").read_text(errors="replace"))
        diagnostics = [f"Generated body line {int(n)-first+1}: {msg}" for n, msg in errors
                       if first <= int(n) <= first + body.count("\n") and "file not found" not in msg.lower()]
        if diagnostics:
            raise CandidateCompileError("\n".join(diagnostics)[:1800])
        proc.check_returncode()
    if not (output / "gelu.so").is_file():
        raise RuntimeError("Compiler did not produce a loadable library")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.candidate, args.output)
