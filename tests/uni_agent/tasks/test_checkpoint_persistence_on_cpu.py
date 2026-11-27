import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest

from uni_agent.ascendc import checkpoints as persist


class FakeHDFS:
    def __init__(self, root):
        self.root = root
        self.bad_count = False
        self.fail_pointer_once = False
        self.directory_uploads = 0
        self.timeout_upload_once = False

    def path(self, uri):
        return self.root / str(uri).removeprefix("hdfs://test/")

    def exists(self, uri):
        return self.path(uri).exists()

    def read(self, uri):
        return self.path(uri).read_bytes()

    def counts(self, uri):
        p = self.path(uri)
        files = [p] if p.is_file() else [x for x in p.rglob("*") if x.is_file()]
        return len(files), sum(x.stat().st_size for x in files) + int(self.bad_count and ".incoming-" in uri)

    def call(self, command, *args, **kwargs):
        if command == "ls":
            base = str(args[-1]); p = self.path(base)
            rows = [f"-rw-r--r-- 3 owner group {f.stat().st_size} 2026-11-26 00:00 {base}/{f.relative_to(p)}"
                    for f in p.rglob("*") if f.is_file()]
            return 0, ("\n".join(rows) + "\n").encode()
        elif command == "mkdir":
            self.path(args[-1]).mkdir(parents=True, exist_ok=True)
        elif command == "put":
            source, destination = Path(args[-2]), self.path(args[-1])
            if "/.latest-" in str(args[-1]) and self.fail_pointer_once:
                self.fail_pointer_once = False
                raise OSError("connection lost after checkpoint commit, before latest pointer")
            if source.is_dir():
                self.directory_uploads += 1
                if self.timeout_upload_once:
                    self.timeout_upload_once = False
                    partial = destination / source.name / "actor/model.pt"
                    partial.parent.mkdir(parents=True, exist_ok=True)
                    partial.write_bytes(b"incomplete")
                    raise TimeoutError("HDFS put timed out")
                shutil.copytree(source, destination / source.name, dirs_exist_ok=True)
            else:
                if destination.is_dir():
                    destination = destination / source.name
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, destination)
        elif command == "mv":
            source, destination = map(self.path, args[-2:])
            source.replace(destination)
        else:
            raise AssertionError(command)
        return 0, b""


class TransferHDFS(FakeHDFS):
    def __init__(self, root):
        super().__init__(root)
        self.puts = []
        self.fail = None

    def call(self, command, *args, **kwargs):
        if command == "put" and ".incoming-" in str(args[-1]) and "manifest" not in str(args[-1]):
            self.puts.append((Path(args[-2]).name, args[args.index("--ct") + 1]))
            if Path(args[-2]).name == self.fail:
                self.fail = None
                raise TimeoutError("injected chunk failure")
        return super().call(command, *args, **kwargs)


class ResumableTest(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.source = root / "global_step_7"
        (self.source / "actor").mkdir(parents=True)
        (self.source / "actor/model.pt").write_bytes(b"model")
        (self.source / "data.pt").write_bytes(b"data")
        (self.source / "transfer_queue").mkdir()
        (self.source / "transfer_queue/state.json").write_bytes(b"queue")
        self.cache = root / "cache"
        self.hdfs = TransferHDFS(root / "remote")
        self.destination = "hdfs://test/authorized-job"
        self.staged = self.destination + "/.incoming-global_step_7/global_step_7"

    def publish(self):
        return persist.publish(self.source, 7, self.destination, self.cache, self.hdfs)

    def test_partial_failure_retries_only_unacknowledged_file_with_serial_chunks(self):
        self.hdfs.fail = "model.pt"
        with self.assertRaises(TimeoutError):
            self.publish()
        self.assertFalse(self.hdfs.exists(self.destination + "/latest_checkpointed_iteration.txt"))
        self.assertEqual(len(self.hdfs.puts), 3)
        self.publish()
        self.assertEqual(self.hdfs.puts[-1], ("model.pt", "1"))
        self.assertEqual(len(self.hdfs.puts), 4)
        self.assertEqual(self.hdfs.read(self.destination + "/latest_checkpointed_iteration.txt"), b"7")

    def test_success_publishes_all_training_state_and_checksum_manifest(self):
        result = self.publish()
        self.assertEqual(result["source_files"], 3)
        self.assertEqual(len(self.hdfs.puts), 3)
        for p in self.source.rglob("*"):
            if p.is_file():
                self.assertEqual(self.hdfs.read(self.destination + "/global_step_7/" + str(p.relative_to(self.source))), p.read_bytes())

    def test_empty_transfer_queue_survives_freeze_and_remote_publication(self):
        (self.source / "transfer_queue/state.json").unlink()
        frozen = persist.freeze_checkpoint(self.source.parent, 7)
        shutil.rmtree(self.source)
        self.source = frozen
        self.publish()
        self.assertTrue(self.hdfs.path(self.destination + "/global_step_7/transfer_queue").is_dir())

    def test_pointer_retry_does_not_repeat_successful_uploads(self):
        self.hdfs.fail_pointer_once = True
        with self.assertRaises(OSError):
            self.publish()
        self.publish()
        self.assertEqual(len(self.hdfs.puts), 3)

    def test_receipt_for_other_digest_cannot_skip_native_upload(self):
        self.hdfs.fail = "model.pt"
        with self.assertRaises(TimeoutError):
            self.publish()
        (self.source / "data.pt").write_bytes(b"DATA")
        self.publish()
        self.assertEqual(len(self.hdfs.puts), 5)
        self.assertEqual(self.hdfs.read(self.destination + "/global_step_7/data.pt"), b"DATA")

    def test_missing_acknowledged_remote_file_is_uploaded_again(self):
        self.hdfs.fail = "model.pt"
        with self.assertRaises(TimeoutError):
            self.publish()
        self.hdfs.path(self.staged + "/data.pt").unlink()
        self.publish()
        self.assertEqual(len(self.hdfs.puts), 5)

    def test_native_fragments_retained_and_unknown_extras_block_publication(self):
        extra = self.hdfs.path(self.staged + "/actor/unknown.pt")
        extra.parent.mkdir(parents=True)
        extra.write_bytes(b"unrecognized")
        with self.assertRaisesRegex(RuntimeError, "Unrecognized extra"):
            self.publish()
        self.assertEqual(extra.read_bytes(), b"unrecognized")
        self.assertFalse(self.hdfs.exists(self.destination + "/global_step_7"))

    def test_moved_destination_cannot_reuse_receipts(self):
        self.hdfs.fail = "model.pt"
        with self.assertRaises(TimeoutError):
            self.publish()
        self.destination += "-new"
        self.publish()
        self.assertEqual(len(self.hdfs.puts), 6)




class SnapshotTest(unittest.TestCase):
    def test_retention_cannot_delete_pending_upload_and_steps_are_unbounded(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "global_step_23"
            (source / "actor").mkdir(parents=True)
            (source / "actor/model.pt").write_bytes(b"actual immutable model bytes")
            (source / "data.pt").write_bytes(b"data")
            (source / "transfer_queue").mkdir()
            (source / "transfer_queue/state.json").write_text("{}")
            (root / "latest_checkpointed_iteration.txt").write_text("23")
            frozen = persist.freeze_checkpoint(root, 23)
            self.assertEqual((frozen/"actor/model.pt").stat().st_ino, (source/"actor/model.pt").stat().st_ino)
            shutil.rmtree(source)
            self.assertEqual(persist.ready_steps(root), [23])
            self.assertEqual((frozen/"actor/model.pt").read_bytes(), b"actual immutable model bytes")
