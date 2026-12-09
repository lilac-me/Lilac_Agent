from pathlib import Path

import pytest

from examples.cuda_operator.checkpoint import CheckpointReader, merge_inventories


def inventory(root, rank):
    actor = root / "actor"
    actor.mkdir(parents=True)
    for kind in ("model", "optim", "extra_state"):
        (actor / f"{kind}_world_size_2_rank_{rank}.pt").write_bytes(bytes([rank + 1]))
    if rank == 0:
        (actor / "fsdp_config.json").write_text('{"world_size":2}')
        (root / "data.pt").write_bytes(b"data")
        (root / "transfer_queue").mkdir()
        (root / "transfer_queue/meta.json").write_text("{}")
    return CheckpointReader(root).inventory()


def test_all_ranks_required_and_conflicts_rejected(tmp_path):
    first = inventory(tmp_path / "first", 0)
    second = inventory(tmp_path / "second", 1)
    assert len(merge_inventories([first, second], 2)) == 9
    with pytest.raises(ValueError, match="Incomplete"):
        merge_inventories([first], 2)
    altered = {"data.pt": dict(first["data.pt"], sha256="wrong")}
    with pytest.raises(ValueError, match="Conflicting"):
        merge_inventories([first, second, altered], 2)
    with pytest.raises(ValueError, match="relative"):
        merge_inventories([{ "../escape": first["data.pt"]}], 2)


def test_reader_detects_changed_checkpoint_and_rejects_unlisted_file(tmp_path):
    p = tmp_path / "file"
    p.write_bytes(b"abcdef")
    reader = CheckpointReader(tmp_path)
    reader.inventory()
    assert reader.read("file", 1, 3) == b"bcd"
    with pytest.raises(ValueError, match="Invalid"):
        reader.read("../file", 0, 3)
    p.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        reader.read("file", 0, 3)


def test_symlink_checkpoint_rejected(tmp_path):
    (tmp_path / "link").symlink_to(Path("/tmp"))
    with pytest.raises(ValueError, match="symlinks"):
        CheckpointReader(tmp_path).inventory()
