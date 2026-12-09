"""Collect synchronous FSDP/TQ checkpoints across node-local disks before publishing."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import time


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(16 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class CheckpointReader:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.files = {}

    def inventory(self):
        for path in sorted(self.root.rglob("*")):
            if path.is_symlink():
                raise ValueError("Checkpoint symlinks are not supported")
            if path.is_file():
                stat = path.stat()
                self.files[str(path.relative_to(self.root))] = {
                    "size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "sha256": digest(path)}
        return self.files

    def read(self, name, offset, length):
        if name not in self.files or not 0 < length <= 16 * 1024 * 1024:
            raise ValueError("Invalid checkpoint chunk request")
        path = self.root / name
        stat = path.stat()
        expected = self.files[name]
        if (stat.st_size, stat.st_mtime_ns) != (expected["size"], expected["mtime_ns"]):
            raise ValueError("Checkpoint changed during collection")
        with path.open("rb") as stream:
            stream.seek(offset)
            return stream.read(length)


def merge_inventories(inventories, world_size):
    files = {}
    for index, inventory in enumerate(inventories):
        for name, record in inventory.items():
            path = Path(name)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError("Invalid checkpoint relative path")
            previous = files.get(name)
            if previous and any(previous[1][k] != record[k] for k in ("size", "sha256")):
                raise ValueError("Conflicting checkpoint files across nodes: " + name)
            files.setdefault(name, (index, record))
    required = {f"actor/{kind}_world_size_{world_size}_rank_{rank}.pt"
                for kind in ("model", "optim", "extra_state") for rank in range(world_size)}
    required.update({"actor/fsdp_config.json", "data.pt"})
    if required - files.keys() or not any(n.startswith("transfer_queue/") for n in files):
        raise ValueError("Incomplete distributed checkpoint: missing rank or dataloader/queue state")
    return files


class GatherCheckpoint:
    def __init__(self, config=None):
        self.config = config

    def on_save(self, trainer, global_step, checkpoint_dir, async_save=False, **kwargs):
        import ray
        from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy
        if async_save:
            raise ValueError("Node-local checkpoint collection requires synchronous saves")
        nodes = json.loads(os.environ["UNI_AGENT_TRAIN_NODE_IDS"])
        control = os.environ["UNI_AGENT_CONTROL_NODE_ID"]
        if ray.get_runtime_context().get_node_id() != control:
            raise ValueError("Checkpoint collector is not on the configured control node")
        destination = Path(os.environ["UNI_AGENT_PERSIST_CHECKPOINT_DIR"])
        destination.mkdir(parents=True, exist_ok=True)
        run = Path(os.environ["UNI_AGENT_T2A_RUN"])
        job = (run / "managed-submitted").read_text().strip()
        upload_status = run / "checkpoint-persistence" / job / "status.json"
        # Keep at most one unacknowledged gathered checkpoint on local disks.
        # A slower HDFS link must apply backpressure rather than fill the disk.
        deadline = time.monotonic() + 12 * 3600
        while True:
            state = json.loads(upload_status.read_text()) if upload_status.exists() else {}
            pending = []
            for old in destination.glob("global_step_*"):
                step = int(old.name.removeprefix("global_step_"))
                if step >= global_step:
                    continue
                if state.get("completed", {}).get(str(step), {}).get("verified"):
                    shutil.rmtree(old)
                else:
                    pending.append(step)
            if not pending:
                break
            if time.monotonic() > deadline:
                raise TimeoutError("Previous checkpoint has no durable HDFS acknowledgment")
            print("Waiting for checkpoint persistence before collection", pending, flush=True)
            time.sleep(30)
        final = destination / f"global_step_{global_step}"
        staging = destination / f".global_step_{global_step}.collecting"
        if final.exists() or staging.exists():
            raise ValueError("Checkpoint collection destination already exists; inspect before retrying")
        readers = []
        try:
            reader = ray.remote(num_cpus=0, max_restarts=0)(CheckpointReader)
            readers = [reader.options(scheduling_strategy=NodeAffinitySchedulingStrategy(node_id=n, soft=False))
                       .remote(checkpoint_dir) for n in nodes]
            inventories = ray.get([r.inventory.remote() for r in readers], timeout=1800)
            world = self.config.trainer.nnodes * self.config.trainer.n_gpus_per_node
            files = merge_inventories(inventories, world)
            staging.mkdir()

            def copy(item):
                name, (index, record) = item
                target = staging / name
                target.parent.mkdir(parents=True, exist_ok=True)
                if nodes[index] == control:
                    os.link(Path(checkpoint_dir) / name, target)
                else:
                    with target.open("xb") as stream:
                        offset = 0
                        while offset < record["size"]:
                            chunk = ray.get(readers[index].read.remote(name, offset, 16 * 1024 * 1024), timeout=120)
                            if not chunk:
                                raise ValueError("Checkpoint stream ended early")
                            stream.write(chunk)
                            offset += len(chunk)
                if target.stat().st_size != record["size"] or digest(target) != record["sha256"]:
                    raise ValueError("Collected checkpoint digest mismatch: " + name)

            with ThreadPoolExecutor(max_workers=4) as pool:
                list(pool.map(copy, files.items()))
            fsdp = json.loads((staging / "actor/fsdp_config.json").read_text())
            if fsdp["world_size"] != world:
                raise ValueError("Checkpoint world size differs from training configuration")
            staging.rename(final)
            marker = destination / "latest_checkpointed_iteration.txt"
            marker.with_suffix(".new").write_text(str(global_step))
            marker.with_suffix(".new").replace(marker)
        finally:
            for reader in readers:
                ray.kill(reader, no_restart=True)
