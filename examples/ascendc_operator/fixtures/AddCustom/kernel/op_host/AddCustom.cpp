// Deterministic plumbing fixture, not a policy-generated training sample.
#include "ops.h"
#include "torch_kernel_helper.h"
#include "tiling/platform/platform_ascendc.h"
#include "aclrtlaunch_AddCustom_kernel.h"
#include <algorithm>
namespace ascend_kernel {
at::Tensor AddCustom(const at::Tensor &input1, const at::Tensor &input2) {
    TORCH_CHECK(input1.scalar_type() == at::kHalf && input2.scalar_type() == at::kHalf, "fixture supports fp16");
    TORCH_CHECK(input1.sizes() == input2.sizes() && input1.is_contiguous() && input2.is_contiguous(), "input contract");
    at::Tensor output = at::empty_like(input1);
    int64_t n = input1.numel();
    if (!n) return output;
    auto platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    int64_t cores = std::min<int64_t>(platform->GetCoreNumAiv(), (n+8191)/8192);
    int64_t span = ((n+cores-1)/cores+15)/16*16;
    uint32_t blockDim = static_cast<uint32_t>(cores);
    EXEC_KERNEL_CMD(AddCustom_kernel, blockDim, input1, input2, output, n, span);
    return output;
}
}
