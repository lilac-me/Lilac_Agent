---
name: cuda-debugging
description: Repair CUDA compiler, launch, dtype, layout and correctness errors from the isolated judge.
---

Read judge_out/metrics_error.log, metrics.json and task_state.json. Identify the first compiler error
and its source location, or the failing workload and comparison report. Do not infer a passing result.
Check binding/kernel signature agreement, CUDA includes, scalar conversion, dispatch types,
contiguity assumptions, index overflow, bounds masks, output shape and the current CUDA stream.
For numerical failures compare operation order, accumulation dtype, reduction normalization,
rounding, approximation mode and edge values against the frozen reference and workload tolerance.
Make one justified correction, then CheckProject. Never change reference/tolerance or special-case a seed.
A device/toolchain/reference infrastructure error requires controller/operator attention, not a fake score.
