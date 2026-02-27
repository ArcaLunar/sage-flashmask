#pragma once
#include <torch/extension.h>

inline void check_startend_row_indices(
    const torch::Tensor& startend_row_indices,
    int batch_size,
    int num_qo_heads,
    int num_kv_heads,
    int kv_len) {
  if (!startend_row_indices.defined() || startend_row_indices.numel() == 0) {
    return;
  }
  TORCH_CHECK(startend_row_indices.is_cuda(), "startend_row_indices must be CUDA");
  TORCH_CHECK(startend_row_indices.dtype() == torch::kInt32, "startend_row_indices must be int32");
  TORCH_CHECK(startend_row_indices.dim() == 4, "startend_row_indices must be rank 4");
  TORCH_CHECK(startend_row_indices.size(0) == batch_size, "startend_row_indices batch mismatch");
  TORCH_CHECK(startend_row_indices.size(2) == kv_len, "startend_row_indices seqlen_k mismatch");
  int heads = startend_row_indices.size(1);
  TORCH_CHECK(heads == 1 || heads == num_kv_heads || heads == num_qo_heads, "startend_row_indices head dim must be 1, num_kv_heads, or num_qo_heads");
}
