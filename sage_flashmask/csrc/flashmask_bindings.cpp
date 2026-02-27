#include <torch/extension.h>
#include <vector>
#include <pybind11/pybind11.h>

namespace sage_flashmask {

std::vector<torch::Tensor> flashmask_sm89_fwd(
    torch::Tensor query,
    torch::Tensor key,
    torch::Tensor value,
    torch::Tensor query_scale,
    torch::Tensor key_scale,
    torch::Tensor value_scale,
    torch::Tensor startend_row_indices,
    torch::Tensor output,
    int tensor_layout,
    int is_causal,
    int qk_quant_gran,
    float sm_scale,
    int return_lse);

std::vector<torch::Tensor> flashmask_sm90_fwd(
    torch::Tensor query,
    torch::Tensor key,
    torch::Tensor value,
    torch::Tensor query_scale,
    torch::Tensor key_scale,
    torch::Tensor value_scale,
    torch::Tensor startend_row_indices,
    torch::Tensor output,
    int tensor_layout,
    int is_causal,
    int qk_quant_gran,
    float sm_scale,
    int return_lse);

void quant_per_block_int8_cuda(torch::Tensor input, torch::Tensor output, torch::Tensor scale, float sm_scale, int block_size, int tensor_layout);
void quant_per_block_int8_cuda(torch::Tensor input, torch::Tensor output, torch::Tensor scale, int block_size, int tensor_layout);
void quant_per_warp_int8_cuda(torch::Tensor input, torch::Tensor output, torch::Tensor scale, int block_size, int warp_block_size, int tensor_layout);
void transpose_pad_permute_cuda(torch::Tensor input, torch::Tensor output, int tensor_layout);
void scale_fuse_quant_cuda(torch::Tensor input, torch::Tensor output, torch::Tensor scale, int num_tokens, float scale_max, int tensor_layout);

}  // namespace sage_flashmask

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("flashmask_sm89_fwd", &sage_flashmask::flashmask_sm89_fwd, "FlashMask SageAttention SM89 forward");
  m.def("flashmask_sm90_fwd", &sage_flashmask::flashmask_sm90_fwd, "FlashMask SageAttention SM90 forward");
  m.def("quant_per_block_int8", pybind11::overload_cast<torch::Tensor, torch::Tensor, torch::Tensor, float, int, int>(&sage_flashmask::quant_per_block_int8_cuda), "Quant per block int8 scaled");
  m.def("quant_per_block_int8_noscale", pybind11::overload_cast<torch::Tensor, torch::Tensor, torch::Tensor, int, int>(&sage_flashmask::quant_per_block_int8_cuda), "Quant per block int8 no scale");
  m.def("quant_per_warp_int8", pybind11::overload_cast<torch::Tensor, torch::Tensor, torch::Tensor, int, int, int>(&sage_flashmask::quant_per_warp_int8_cuda), "Quant per warp int8");
  m.def("transpose_pad_permute", pybind11::overload_cast<torch::Tensor, torch::Tensor, int>(&sage_flashmask::transpose_pad_permute_cuda), "Transpose pad permute");
  m.def("scale_fuse_quant", pybind11::overload_cast<torch::Tensor, torch::Tensor, torch::Tensor, int, float, int>(&sage_flashmask::scale_fuse_quant_cuda), "Scale fuse quant");
}
