"""Explicit CUDA judge targets, kept separate from the NPU policy device."""

CUDA_JUDGE_DEVICES = ("NVIDIA L20", "NVIDIA H20")


def cuda_judge_device(device=None):
    device = "NVIDIA L20" if device is None else device
    if device not in CUDA_JUDGE_DEVICES:
        raise ValueError("CUDA judge requires an explicit NVIDIA L20 or NVIDIA H20 target")
    return device
