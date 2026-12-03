// Deterministic acceptance fixture; never copied into a policy's initial workspace.
#include <torch/extension.h>
torch::Tensor forward_cuda(torch::Tensor input);
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &forward_cuda);
}
