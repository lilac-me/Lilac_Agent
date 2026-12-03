// GELU exact-erf acceptance fixture for contiguous FP32/FP16/BF16 tensors.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cmath>

template <typename scalar_t>
__global__ void gelu_kernel(const scalar_t* input, scalar_t* output, int64_t count) {
    int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < count) {
        float x = static_cast<float>(input[index]);
        output[index] = static_cast<scalar_t>(0.5f * x * (1.0f + erff(x * 0.7071067811865475f)));
    }
}

torch::Tensor forward_cuda(torch::Tensor input) {
    TORCH_CHECK(input.is_cuda() && input.is_contiguous(), "Expected contiguous CUDA input");
    TORCH_CHECK(input.scalar_type() == at::kFloat || input.scalar_type() == at::kHalf ||
                input.scalar_type() == at::kBFloat16, "Expected FP32, FP16 or BF16");
    c10::cuda::CUDAGuard guard(input.device());
    auto output = torch::empty_like(input);
    int64_t count = input.numel();
    if (count == 0) return output;
    const int threads = 256;
    const int blocks = static_cast<int>((count + threads - 1) / threads);
    auto stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES_AND2(at::ScalarType::Half, at::ScalarType::BFloat16,
                                  input.scalar_type(), "gelu_fixture", [&] {
        gelu_kernel<scalar_t><<<blocks, threads, 0, stream>>>(
            input.data_ptr<scalar_t>(), output.data_ptr<scalar_t>(), count);
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
