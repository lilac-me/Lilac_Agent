import pickle

import pytest
import torch
from tensordict import TensorDict

from verl.utils import tensordict_utils as tu
from verl.utils.ulysses import ulysses_pad


@pytest.mark.parametrize("lengths", [[13, 13, 13], [13, 17, 128], [262144, 262144]])
@pytest.mark.parametrize("serialized", [False, True])
def test_queue_position_storage_is_repacked_before_cp(lengths, serialized):
    # This is the real queue's field-packing implementation, including its
    # equal-length ragged-axis choice and variable-length strided fallback.
    from transfer_queue.storage.managers.simple_storage_manager import AsyncSimpleStorageManager

    ids = [torch.arange(n) for n in lengths]
    positions = [x.repeat(4, 1) + 1000000 * i for i, x in enumerate(ids)]
    batch = TensorDict(
        {
            "input_ids": AsyncSimpleStorageManager._pack_field_values(ids),
            "position_ids": AsyncSimpleStorageManager._pack_field_values(positions),
        },
        batch_size=[len(ids)],
    )
    if serialized:
        batch = pickle.loads(pickle.dumps(batch))
    tu.maybe_fix_3d_position_ids(batch)
    assert batch["position_ids"]._ragged_idx == 2
    assert batch["position_ids"].shape[1] == 4
    # Training calls the normalizer again; it must be idempotent.
    tu.maybe_fix_3d_position_ids(batch)
    for i, micro in enumerate(tu.chunk_tensordict(batch, len(ids))):
        actual = micro["position_ids"].values()
        torch.testing.assert_close(actual, positions[i])
        tokens, pos, pad = ulysses_pad(
            micro["input_ids"].values().unsqueeze(0), actual.unsqueeze(1), sp_size=4
        )
        assert tokens.shape[-1] == pos.shape[-1] == lengths[i] + pad


def test_mismatched_positions_are_rejected():
    batch = TensorDict(
        {
            "input_ids": tu.nested_tensor_from_tensor_list([torch.arange(10)]),
            "position_ids": tu.nested_tensor_from_tensor_list([torch.ones(4, 9)], ragged_idx=2),
        },
        batch_size=[1],
    )
    with pytest.raises(ValueError, match="input token lengths"):
        tu.maybe_fix_3d_position_ids(batch)
