#pragma once

#include "sagev2_common.h"
#include <cstdint>
#include <cuda_runtime.h>

namespace sagev2 {

struct ForwardWorkspace {
  int8_t* q_int4;
  int8_t* k_int4;
  uint8_t* v_fp8;
  float* q_scale;
  float* k_scale;
  float* v_scale;
};

void launch_quantize_qk_int4(
    const SageV2ForwardParams& params,
    const void* input,
    int num_heads,
    int num_tokens,
    int64_t batch_stride,
    int64_t head_stride,
    int64_t seq_stride,
    int8_t* output,
    float* scale,
    cudaStream_t stream);

void launch_quantize_v_fp8(
    const SageV2ForwardParams& params,
    const void* input,
    uint8_t* output,
    float* scale,
    cudaStream_t stream);

void launch_attention_forward(
    const SageV2ForwardParams& params,
    const ForwardWorkspace& workspace,
    cudaStream_t stream);

}  // namespace sagev2
