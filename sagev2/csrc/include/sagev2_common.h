#pragma once

#include <cuda_runtime.h>
#include <cstdint>

enum SageV2Status : int {
  SAGEV2_STATUS_SUCCESS = 0,
  SAGEV2_STATUS_INVALID_ARGUMENT = 1,
  SAGEV2_STATUS_CUDA_ERROR = 2,
  SAGEV2_STATUS_RUNTIME_ERROR = 3,
};

enum SageV2DType : int {
  SAGEV2_DTYPE_FP16 = 0,
  SAGEV2_DTYPE_BF16 = 1,
};

enum SageV2TensorLayout : int {
  SAGEV2_LAYOUT_NHD = 0,
  SAGEV2_LAYOUT_HND = 1,
};

struct SageV2ForwardParams {
  void* q_ptr;
  void* k_ptr;
  void* v_ptr;
  void* o_ptr;
  void* lse_ptr;
  const int32_t* startend_row_indices_ptr;

  int64_t q_batch_stride;
  int64_t q_head_stride;
  int64_t q_seq_stride;
  int64_t k_batch_stride;
  int64_t k_head_stride;
  int64_t k_seq_stride;
  int64_t v_batch_stride;
  int64_t v_head_stride;
  int64_t v_seq_stride;
  int64_t o_batch_stride;
  int64_t o_head_stride;
  int64_t o_seq_stride;

  int batch_size;
  int num_q_heads;
  int num_kv_heads;
  int qo_len;
  int kv_len;
  int head_dim;

  int tensor_layout;
  int dtype;
  int is_causal;
  int return_lse;
  int mask_num_heads;
  int mask_num_bounds;

  float sm_scale;
  cudaStream_t stream;
};
