---
name: cuda-performance
description: Optimize a correct CUDA kernel using same-device per-workload measurements.
---

Read judge_out/performance.json and the passing workload list. Both CUDA and PyTorch reference
latency are measured on the same L20 with warmup and synchronization; compilation is excluded.
Prioritize expensive workloads; consider launch overhead, memory coalescing, vectorization,
block size, occupancy, shared-memory use and fusing operations. L20 is not a Hopper target:
do not assume Hopper-specific instructions or code tuned for another GPU will work.
Preserve correctness across every dtype and shape. Change one hypothesis at a time and CheckProject.
Never return cached outputs, inspect the judge, manipulate timers, or use benchmark-dependent branches.
The runner preserves the best measured source; a fresh isolated final job determines training reward.
