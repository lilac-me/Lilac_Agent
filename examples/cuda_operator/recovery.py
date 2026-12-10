"""Validate a saved initial rollout batch before its first optimizer update.

This is deliberately limited to an interrupted, synchronous initial batch. It
is not a replay buffer and cannot restore partially updated model weights.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def signature(prompt, metadata):
    def plain(value):
        if hasattr(value, "tolist"):
            return plain(value.tolist())
        if isinstance(value, dict):
            return {key: plain(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [plain(item) for item in value]
        return value
    return hashlib.sha256(json.dumps(plain([prompt, metadata]), sort_keys=True,
                                    separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def checked_file(root, relative, expected):
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()) or digest(path) != expected:
        raise ValueError(f"Recovery file mismatch: {relative}")
    return path


def load_bundle(path, *, model_path, dataset_path):
    path = Path(path)
    manifest = json.loads(path.read_text())
    if (manifest.get("schema_version") != 1 or manifest.get("source_optimizer_steps") != 0
            or manifest.get("source_step") != 1 or manifest.get("weight_version") != 0):
        raise ValueError("Recovery only supports the original policy before any optimizer update")
    if str(Path(model_path).resolve()) != manifest["model_path"]:
        raise ValueError("Recovery model path changed")
    model_files = manifest["model_files"]
    actual_weights = {p.name for p in Path(model_path).glob("*.safetensors")}
    if not actual_weights or actual_weights != {name for name in model_files if name.endswith(".safetensors")}:
        raise ValueError("Recovery model shard set changed")
    for relative, sha in model_files.items():
        checked_file(Path(model_path), relative, sha)
    if digest(dataset_path) != manifest["dataset_sha256"]:
        raise ValueError("Recovery dataset changed")
    entries = {}
    for entry in manifest["entries"]:
        key = (entry["sample_signature"], entry["session_index"])
        if key in entries:
            raise ValueError("Duplicate recovery session")
        meta_path = checked_file(path.parent, entry["meta"], entry["meta_sha256"])
        arrays_path = checked_file(path.parent, entry["arrays"], entry["arrays_sha256"])
        final_path = checked_file(path.parent, entry["final"], entry["final_sha256"])
        meta, final = json.loads(meta_path.read_text()), json.loads(final_path.read_text())
        if meta["session_id"] != entry["source_session"] or final["session_id"] != entry["source_session"]:
            raise ValueError("Recovery session identity mismatch")
        if meta["num_trajectories"] != 1 or len(meta["trajectories"]) != 1:
            raise ValueError("Recovery requires one text trajectory per session")
        row = meta["trajectories"][0]
        if row["has_routed_experts"] or not row["has_logprobs"]:
            raise ValueError("Recovery dump lacks complete token data")
        reward = row["reward_score"]
        if not math.isfinite(reward) or reward != final["reward"]:
            raise ValueError("Recovery reward differs from the original final judgment")
        with np.load(arrays_path, allow_pickle=False) as archive:
            arrays = {name: archive["traj0_" + name] for name in
                      ("prompt_ids", "response_ids", "response_mask", "response_logprobs")}
        expected_types = {"prompt_ids": np.int32, "response_ids": np.int32,
                          "response_mask": np.int8, "response_logprobs": np.float32}
        for name, array in arrays.items():
            length = row["prompt_len"] if name == "prompt_ids" else row["response_len"]
            if array.ndim != 1 or len(array) != length or length <= 0 or array.dtype != expected_types[name]:
                raise ValueError("Recovery array shape or dtype mismatch")
        if (not np.isin(arrays["response_mask"], [0, 1]).all()
                or arrays["response_mask"].sum() != row["model_token_count"]
                or not np.isfinite(arrays["response_logprobs"]).all()
                or (arrays["prompt_ids"] < 0).any() or (arrays["response_ids"] < 0).any()):
            raise ValueError("Invalid recovery token data")
        entries[key] = {"entry": entry, "row": row, "final": final,
                        "arrays": {name: array.tolist() for name, array in arrays.items()}}
    if len(entries) != manifest["expected_sessions"] or not entries:
        raise ValueError("Incomplete recovery batch")
    return manifest, entries
