"""Site CLI boundary. Authentication is owned by the remote host's official CLIs.

No browser cookies, local user credentials or tokens are copied into a run.
"""
import json
import os
import shlex
import subprocess
import sys
import base64
import time
from pathlib import Path


def local_run(command, timeout=50):
    proc = subprocess.run(shlex.split(command), capture_output=True, text=True, timeout=timeout)
    return {"exit_code": proc.returncode, "is_timed_out": False, "stdout": proc.stdout, "stderr": proc.stderr}


def main(args):
    # A site may supply an official service-account wrapper as an argv JSON array.
    override = os.environ.get("UNI_AGENT_PLATFORM_COMMAND")
    if override:
        prefix = json.loads(override)
        if not isinstance(prefix, list) or not prefix or not all(isinstance(s, str) for s in prefix):
            raise ValueError("UNI_AGENT_PLATFORM_COMMAND must be an argv array")
        return subprocess.run([*prefix, *args]).returncode
    env = dict(os.environ)
    site_path = os.getenv("UNI_AGENT_PLATFORM_CONFIG")
    site = json.loads(Path(site_path).read_text()) if site_path else {}
    if site.get("ssh_identity"):
        identity = Path(site["ssh_identity"])
        known_hosts = Path(site["ssh_known_hosts"])
        if not identity.is_absolute() or not known_hosts.is_absolute() or not identity.is_file():
            raise ValueError("The control host must provide an existing SSH identity and absolute known-hosts path")
        env.update(UNI_AGENT_SSH_IDENTITY=str(identity), UNI_AGENT_SSH_KNOWN_HOSTS=str(known_hosts))
        env["PATH"] = str(Path(__file__).parent / "ssh-bin") + os.pathsep + env["PATH"]
    merlin = os.getenv("MERLIN_CLI", "merlin-cli")
    token = None
    if os.getenv("UNI_AGENT_USE_MERLIN_AUTH") == "1":
        cached = subprocess.run([merlin, "--control-plane", "cn", "login", "get-jwt"],
                                capture_output=True, text=True, timeout=30)
        try:
            value = json.loads(cached.stdout).get("jwt_token", "")
            claims = value.split(".")[1]
            expiry = json.loads(base64.urlsafe_b64decode(claims + "=" * (-len(claims) % 4)))["exp"]
            if expiry > time.time() + 60:
                token = value
        except (ValueError, IndexError, KeyError):
            pass
        if not token:
            print(json.dumps({"status": "error", "error": {"code": "LOCAL_BYTECLOUD_SESSION_UNAVAILABLE"}}))
            return 2
        env["ADCLI_USER_CLOUD_JWT"] = token
    if args[:1] == ["--merlin"]:
        command = [merlin, "--control-plane", "cn", *(["--token", token] if token else []), *args[1:]]
    else:
        command = [os.getenv("ADCLI", "adcli"), "--json", *args]
    proc = subprocess.run(command, env=env, capture_output=True, text=True)
    try:
        result = json.loads(proc.stdout)
    except ValueError:
        result = {}
    code = (result.get("error") or {}).get("code")
    if code in {"AUTH_REQUIRED", "UNAUTHORIZED", "TOKEN_EXPIRED", "NEED_LOGIN"}:
        print(json.dumps({"status": "error", "error": {"code": "LOCAL_BYTECLOUD_SESSION_UNAVAILABLE"}}))
        return 2
    sys.stdout.write(proc.stdout)
    # Do not emit CLI stderr, which may contain an authentication URL or token.
    return proc.returncode


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
