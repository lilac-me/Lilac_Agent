"""Convert an existing AscendC operator JSONL split into Uni-Agent / verl parquet."""

import argparse
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from uni_agent.tasks.ascendc.task import operator_name


def convert(row, index):
    metadata = row["metadata"]
    if metadata.get("operator_backend", "ascendc") != "ascendc":
        raise ValueError(f"Row {index} is not an AscendC task")
    name = operator_name(metadata["op_name"])
    prompt = row["prompt"]
    if (not isinstance(prompt, list) or len(prompt) != 1 or prompt[0]["role"] != "user"
        or not isinstance(prompt[0]["content"], str) or not prompt[0]["content"].strip()):
        raise ValueError(f"Row {index} must contain one user instruction")
    task_metadata = {"op_name": name}
    if "gelu_seed" in metadata:
        seed = metadata["gelu_seed"]
        if type(seed) is not int or seed < 0 or seed > 2**31 - 1:
            raise ValueError(f"Invalid GELU workload seed in row {index}")
        task_metadata["gelu_seed"] = seed
    return {
        "agent_name": "task", "data_source": "ascendc_operator", "prompt": prompt,
        "reward_model": {"style": "rule", "ground_truth": name},
        "extra_info": {"index": index, "tools_kwargs": {"task": {"name": "ascendc_operator", "metadata": task_metadata}}},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.input.open() as f:
        rows = [convert(json.loads(line), i) for i, line in enumerate(f) if line.strip()]
    if not rows:
        raise ValueError("Empty AscendC dataset")
    with args.output.open("xb") as f:
        pq.write_table(pa.Table.from_pylist(rows), f)


if __name__ == "__main__":
    main()
