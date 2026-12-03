---
name: cuda-kernel-generation
description: Generate a CUDA C++ kernel and its PyTorch extension binding for the supplied operator.
---

Read the reference and complete workload list. Determine the input order, scalars, optional values,
tensor lists, output structure, layouts and tolerances. The initial one-input signature is a placeholder;
change BOTH source files to match the actual operator. Expose `forward` using `PYBIND11_MODULE`.

Use `.cpp` for the binding/argument checks and `.cu` for device kernels and launch wrappers.
Use `at::cuda::getCurrentCUDAStream()`, a CUDA device guard, checked sizes/dtypes and launch checks.
The judge compiles with PyTorch `cpp_extension.load`, `-O3`, and the actual device's architecture.
Use TORCH_EXTENSION_NAME, not a fixed module name. Do not supply setup.py or compilation flags.

Start with a correct implementation for every workload, including tail elements and empty tensors.
Allocate outputs with input options; support the task's float32/float16/bfloat16 or other declared types.
Compute in an appropriate accumulator type and respect the reference's exact GELU mode/epsilon/axis.
Only allocation, metadata, binding and launch glue may use PyTorch C++ APIs; implement math in CUDA.
Do not use input mutation, CPU computation, ATen math, benchmark detection, reference access or I/O.

Submit both files using SubmitProject(host=..., device=...) or Write then CheckProject.
Use cuda-debugging for compile/runtime/correctness feedback and cuda-performance after correctness.
These are Lilac's initial GPU instructions, not the AscendC cannbot translator.
