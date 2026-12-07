---
name: cuda-performance
description: Optimize a correct CUDA kernel using same-device per-workload measurements.
---

Read judge_out/performance.json and the passing workload list. Both CUDA and PyTorch reference
latency are measured on the same bound GPU with warmup and synchronization; compilation is excluded.
Prioritize expensive workloads; consider launch overhead, memory coalescing, vectorization,
block size, occupancy, shared-memory use and fusing operations. Read CLAUDE.md for the bound
device and the judge feedback for the actual hardware. L20 and H20 are different targets;
do not assume architecture-specific instructions or tuning transfer between them.
Preserve correctness across every dtype and shape. Change one hypothesis at a time and CheckProject.
Never return cached outputs, inspect the judge, manipulate timers, or use benchmark-dependent branches.
The runner preserves the best measured source; a fresh isolated final job determines training reward.
