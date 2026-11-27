"""Persist completed training checkpoints to this worker's platform-assigned HDFS directory.

The trainer is never interrupted. Only checkpoints acknowledged by its completed-step
marker are copied. Native HDFS transfer checksums, source SHA256 manifests, remote
file counts/byte counts, and an atomic rename protect the published restore path.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import shutil
import subprocess
import time
import uuid


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".new")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temp, path)


class HDFS:
    def __init__(self, error_directory=None):
        self.error_directory = error_directory

    def call(self, *args, timeout=90, allowed=(0,)):
        with subprocess.Popen([os.getenv("UNI_AGENT_HDFS", "/opt/tiger/hdfs_client/bin/hdfs"), *map(str, args)],
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              start_new_session=True) as proc:
            try:
                out, err = proc.communicate(timeout=timeout)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.communicate(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.communicate()
                raise TimeoutError("HDFS " + args[0] + " timed out")
            if proc.returncode not in allowed:
                diagnostic = ""
                if self.error_directory is not None:
                    self.error_directory.mkdir(parents=True, exist_ok=True)
                    path = self.error_directory / (time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex + ".log")
                    # Preserve native errors on the worker; do not print credentials or full commands.
                    path.write_bytes(err)
                    diagnostic = " [native error: " + path.name + "]"
                raise RuntimeError("HDFS " + args[0] + " failed" + diagnostic + ": " + err.decode(errors="replace")[-900:])
            return proc.returncode, out

    def exists(self, path):
        code, _ = self.call("test", "-e", path, allowed=(0, 1))
        return code == 0

    def read(self, path):
        return self.call("cat", path)[1]

    def counts(self, path):
        lines = self.call("count", path)[1].decode().splitlines()
        rows = [x.split() for x in lines if len(x.split()) >= 4 and all(v.isdigit() for v in x.split()[:3])]
        if len(rows) != 1:
            raise ValueError("Unexpected native HDFS count response")
        return int(rows[0][1]), int(rows[0][2])


def source_stats(source):
    stats = {}
    for p in sorted(source.rglob("*")):
        if p.is_symlink():
            raise ValueError("Checkpoint symlink needs explicit review: " + str(p.relative_to(source)))
        if p.is_file():
            st = p.stat()
            stats[str(p.relative_to(source))] = {"size": st.st_size, "mtime_ns": st.st_mtime_ns}
    return stats


def build_manifest(source, step, cache):
    if not (source / "actor").is_dir() or not (source / "data.pt").is_file() or not (source / "transfer_queue").is_dir():
        raise ValueError("Completed checkpoint must include actor, dataloader, and TransferQueue state")
    stats = source_stats(source)
    manifest_path = cache / (source.name + ".manifest.json")
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text())
        old_stats = {k: {f: v[f] for f in ("size", "mtime_ns")} for k, v in old["files"].items()}
        if old["source"] == str(source) and old["step"] == step and old_stats == stats and "directories" in old:
            return old, manifest_path
    entries = {}
    for name, info in stats.items():
        digest = hashlib.sha256()
        with (source / name).open("rb") as f:
            for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        entries[name] = {**info, "sha256": digest.hexdigest()}
    if source_stats(source) != stats:
        raise RuntimeError("Checkpoint changed while hashing; refusing to publish it")
    manifest = {"version": 1, "step": step, "source": str(source), "files": entries,
                "directories": sorted(str(p.relative_to(source)) for p in source.rglob("*") if p.is_dir())}
    atomic_json(manifest_path, manifest)
    return manifest, manifest_path


def clean_uploaded_staging(staged, manifest, destination, hdfs):
    """Validate completed native uploads and retain obsolete transport fragments.

    Only called after a successful put (or its durable acknowledgment). The
    uploader lock excludes another writer, so leftover native temporary files
    can be moved without touching active chunks or checkpoint contents.
    """
    files = {}
    for line in hdfs.call("ls", "-R", staged)[1].decode().splitlines():
        fields = line.split()
        if len(fields) == 8 and fields[0].startswith("-") and fields[-1].startswith(staged + "/"):
            files[fields[-1][len(staged) + 1:]] = int(fields[4])
    for name, info in manifest["files"].items():
        if files.get(name) != info["size"]:
            raise RuntimeError("Completed native upload has a missing or wrong-size file: " + name)
    extras = set(files) - set(manifest["files"]) - {"uni-agent-checkpoint-manifest.json"}
    recognized = re.compile(r"^(.*?)(?:\.[0-9a-f-]{36}\.part[0-9]+)?\._COPYING_$")
    for name in extras:
        match = recognized.fullmatch(name)
        if not match or match[1] not in manifest["files"]:
            raise RuntimeError("Unrecognized extra file in upload staging: " + name)
    if extras:
        quarantine = destination + "/.abandoned-" + Path(staged).name + "-" + uuid.uuid4().hex
        for parent in {str(Path(name).parent) for name in extras}:
            hdfs.call("mkdir", "-p", quarantine + "/" + parent)
        def move(name):
            hdfs.call("mv", staged + "/" + name, quarantine + "/" + name)
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(move, sorted(extras)))
    return len(extras)


def upload_files(source, staged, manifest, cache, hdfs):
    """Persist native success per immutable file, so retries do not resend the whole checkpoint."""
    receipts = cache / (source.name + ".file-transfers")
    receipts.mkdir(parents=True, exist_ok=True)
    for parent in set(manifest.get("directories", [])) | {str(Path(name).parent) for name in manifest["files"]}:
        hdfs.call("mkdir", "-p", staged + "/" + parent)

    def upload(item):
        name, info = item
        remote = staged + "/" + name
        receipt = receipts / (hashlib.sha256(name.encode()).hexdigest() + ".json")
        identity = {"destination": remote, "sha256": info["sha256"], "size": info["size"]}
        previous = json.loads(receipt.read_text()) if receipt.exists() else {}
        same = previous.get("identity") == identity
        if same and previous.get("complete") and hdfs.exists(remote) and hdfs.counts(remote) == (1, info["size"]):
            return
        failures = previous.get("failures", 0) if same else 0
        try:
            # A failed chunk-parallel transfer gets a single chunk stream on retry.
            hdfs.call("put", "-f", "-t", "1", "--ct", "1" if failures else "4",
                      source / name, remote, timeout=43200)
            if hdfs.counts(remote) != (1, info["size"]):
                raise RuntimeError("Native file upload size differs: " + name)
        except Exception:
            atomic_json(receipt, {"identity": identity, "complete": False, "failures": failures + 1})
            raise
        atomic_json(receipt, {"identity": identity, "complete": True, "failures": failures})

    with ThreadPoolExecutor(max_workers=2) as pool:
        # All in-flight writes finish before publication or another attempt.
        results = list(pool.map(upload, sorted(manifest["files"].items())))


def publish(source, step, destination, cache, hdfs):
    manifest, manifest_path = build_manifest(source, step, cache)
    manifest_bytes = manifest_path.read_bytes()
    expected = (len(manifest["files"]), sum(x["size"] for x in manifest["files"].values()))
    published_expected = (expected[0] + 1, expected[1] + len(manifest_bytes))
    final = destination + "/" + source.name
    manifest_name = "uni-agent-checkpoint-manifest.json"
    hdfs.call("mkdir", "-p", destination)
    if hdfs.exists(final):
        if hdfs.read(final + "/" + manifest_name) != manifest_bytes or hdfs.counts(final) != published_expected:
            raise RuntimeError("Existing published checkpoint differs; refusing to overwrite it")
    else:
        incoming = destination + "/.incoming-" + source.name
        staged = incoming + "/" + source.name
        hdfs.call("mkdir", "-p", incoming)
        acknowledgment_path = cache / (source.name + ".uploaded.json")
        acknowledgment = {"staged": staged, "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest()}
        if not acknowledgment_path.exists() or json.loads(acknowledgment_path.read_text()) != acknowledgment:
            # Full optimizer checkpoints are ~306 GiB. A healthy transfer may
            # exceed two hours; allow a slow link and parallelize native chunks.
            upload_files(source, staged, manifest, cache, hdfs)
            atomic_json(acknowledgment_path, acknowledgment)
        # Metadata/commit retries must not repeat an already successful 306 GiB
        # transfer. Native clients can retain fragments from earlier failures.
        clean_uploaded_staging(staged, manifest, destination, hdfs)
        # A prior retry may already have uploaded the manifest before losing its acknowledgment.
        counts = hdfs.counts(staged)
        if counts not in (expected, published_expected):
            raise RuntimeError("Incomplete checkpoint transfer: file or byte counts differ")
        hdfs.call("put", "-f", manifest_path, staged + "/" + manifest_name)
        if hdfs.read(staged + "/" + manifest_name) != manifest_bytes or hdfs.counts(staged) != published_expected:
            raise RuntimeError("Staged checkpoint validation failed")
        now = source_stats(source)
        before = {k: {f: v[f] for f in ("size", "mtime_ns")} for k, v in manifest["files"].items()}
        if now != before:
            raise RuntimeError("Local checkpoint changed during transfer")
        hdfs.call("mv", staged, final)
    pointer = cache / "latest_checkpointed_iteration.txt"
    pointer.write_text(str(step))
    temporary_pointer = destination + "/.latest-" + uuid.uuid4().hex
    hdfs.call("put", pointer, temporary_pointer)
    hdfs.call("mv", "-f", temporary_pointer, destination + "/latest_checkpointed_iteration.txt")
    return {"step": step, "hdfs": final, "source_files": expected[0], "source_bytes": expected[1],
            "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
            "verified": "native transfer checksum; source SHA256 manifest; remote file/byte counts and manifest readback",
            "completed_at": time.strftime("%Y-%m-%d %H:%M:%S")}


def ready_steps(root):
    marker = root / "latest_checkpointed_iteration.txt"
    if not marker.exists():
        return []
    try:
        completed = int(marker.read_text().strip())
    except ValueError:
        return []  # The trainer may be replacing/writing its tiny completion marker.
    return sorted(set(int(path.name.removeprefix("global_step_")) for path in [
                  *root.glob("global_step_*"), *(root / ".persistence_snapshots").glob("global_step_*")]
                  if path.is_dir() and re.fullmatch(r"global_step_[0-9]+", path.name)
                  and 0 < int(path.name.removeprefix("global_step_")) <= completed))


def freeze_checkpoint(root, step):
    """Retain acknowledged files through trainer retention cleanup without copying tensor bytes."""
    source = root / f"global_step_{step}"
    destination = root / ".persistence_snapshots" / source.name
    if destination.is_dir():
        return destination
    temporary = destination.with_name(".pending-"+source.name+"-"+uuid.uuid4().hex)
    temporary.mkdir(parents=True)
    before = source_stats(source)
    for directory in source.rglob("*"):
        if directory.is_dir():
            (temporary / directory.relative_to(source)).mkdir(parents=True, exist_ok=True)
    for name in before:
        target = temporary / name
        target.parent.mkdir(parents=True, exist_ok=True)
        os.link(source / name, target)
    if source_stats(source) != before:
        raise RuntimeError("Checkpoint changed while freezing its acknowledged files")
    temporary.rename(destination)
    return destination


def main(args):
    assigned = os.environ["RH2_CHECKPOINT_HDFS"].rstrip("/")
    if not assigned.startswith("hdfs://") or args.job != (args.run / "managed-submitted").read_text().strip():
        raise ValueError("Checkpoint destination must belong to the currently submitted training job")
    destination = assigned + "/" + args.job
    cache = args.run / "checkpoint-persistence" / args.job
    cache.mkdir(parents=True, exist_ok=True)
    lock = (cache / "uploader.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state_path = cache / "status.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {"job": args.job, "destination": destination, "completed": {}}
    if state["job"] != args.job or state["destination"] != destination:
        raise ValueError("Stored checkpoint upload identity differs from this worker")
    hdfs = HDFS(cache / "native-errors")
    print("Checkpoint persistence waiting", destination, flush=True)
    while True:
        try:
            for step in ready_steps(args.source):
                if str(step) in state["completed"]:
                    continue
                state.update(phase="uploading", active_step=step, last_error=None)
                atomic_json(state_path, state)
                print("Uploading completed checkpoint", step, flush=True)
                frozen = freeze_checkpoint(args.source, step)
                state["completed"][str(step)] = publish(frozen, step, destination, cache, hdfs)
                state.update(phase="waiting", active_step=None)
                atomic_json(state_path, state)
                shutil.rmtree(frozen)  # Only our retained hardlinks, after durable publication acknowledgment.
                print("Checkpoint durably published", step, flush=True)
            if str(args.steps) in state["completed"]:
                state["phase"] = "complete"
                atomic_json(state_path, state)
                return
            watch = args.run / "logs" / ("watch-" + args.job + ".log")
            if watch.exists():
                lines = [line for line in watch.read_text(errors="replace").splitlines() if ' {"status":' in line]
                if lines:
                    status = json.loads(lines[-1].split(" ", 1)[1])["status"]
                    if status not in ("PENDING", "RUNNING"):
                        # A final checkpoint may have appeared while an earlier upload was in progress.
                        if any(str(step) not in state["completed"] for step in ready_steps(args.source)):
                            continue
                        state.update(phase="training_ended", training_status=status)
                        atomic_json(state_path, state)
                        print("Training ended; retained available completed checkpoints", status, flush=True)
                        return
            state.update(phase="waiting", heartbeat=time.time())
            atomic_json(state_path, state)
        except Exception as exc:
            state.update(phase="retry_wait", last_error=type(exc).__name__ + ": " + str(exc)[:900], heartbeat=time.time())
            atomic_json(state_path, state)
            print("Checkpoint persistence will retry", state["last_error"], flush=True)
        time.sleep(45)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("job")
    parser.add_argument("--steps", type=int, required=True)
    main(parser.parse_args())
