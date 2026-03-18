#include "sagev2_kernels.h"

#include "numeric_conversion.cuh"
#include "sagev2_cuda_check.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace sagev2 {

namespace {

constexpr float kNegLarge = -1.0e20f;

template <typename T>
__device__ __forceinline__ float load_to_float(const T* ptr) {
  if constexpr (std::is_same<T, half>::value) {
    return __half2float(*ptr);
  } else {
    return __bfloat162float(*ptr);
  }
}

template <typename T>
__device__ __forceinline__ void store_from_float(T* ptr, float v) {
  if constexpr (std::is_same<T, half>::value) {
    *ptr = __float2half_rn(v);
  } else {
    *ptr = __float2bfloat16_rn(v);
  }
}

__device__ __forceinline__ int8_t float_to_int4_rn(float x) {
  float clamped = fminf(7.0f, fmaxf(-8.0f, nearbyintf(x)));
  return static_cast<int8_t>(clamped);
}

__device__ __forceinline__ bool is_masked(
    const SageV2ForwardParams params,
    int batch_idx,
    int q_head_idx,
    int q_idx,
    int k_idx) {
  bool masked = false;
  if (params.is_causal) {
    int causal_cutoff = k_idx - (params.kv_len - params.qo_len);
    if (causal_cutoff < 0) {
      causal_cutoff = 0;
    }
    masked = q_idx < causal_cutoff;
  }
  if (params.startend_row_indices_ptr == nullptr || params.mask_num_heads == 0) {
    return masked;
  }
  int kv_head_idx = q_head_idx / (params.num_q_heads / params.num_kv_heads);
  int mask_head_idx = params.mask_num_heads == 1 ? 0 : kv_head_idx;
  size_t base = ((((size_t)batch_idx * params.mask_num_heads + mask_head_idx) * params.kv_len) + k_idx) * params.mask_num_bounds;
  const int32_t* entry = params.startend_row_indices_ptr + base;
  bool has_end = (params.is_causal && params.mask_num_bounds == 2) || (!params.is_causal && params.mask_num_bounds == 4);
  if (has_end) {
    masked = masked || (q_idx >= entry[0] && q_idx < entry[1]);
  } else {
    masked = masked || (q_idx >= entry[0]);
  }
  if (!params.is_causal) {
    if (has_end) {
      masked = masked || (q_idx >= entry[2] && q_idx < entry[3]);
    } else {
      masked = masked || (q_idx < entry[1]);
    }
  }
  return masked;
}

template <typename T>
__global__ void quantize_qk_int4_kernel(
    const T* input,
    int8_t* output,
    float* scale,
    int batch_size,
    int num_heads,
    int num_tokens,
    int head_dim,
    int tensor_layout,
    int64_t batch_stride,
    int64_t head_stride,
    int64_t seq_stride) {
  int row = blockIdx.x;
  int total_rows = batch_size * num_heads * num_tokens;
  if (row >= total_rows) {
    return;
  }
  int token_idx = row % num_tokens;
  int tmp = row / num_tokens;
  int head_idx = tmp % num_heads;
  int batch_idx = tmp / num_heads;

  int64_t input_base;
  if (tensor_layout == SAGEV2_LAYOUT_HND) {
    input_base = batch_idx * batch_stride + head_idx * head_stride + token_idx * seq_stride;
  } else {
    input_base = batch_idx * batch_stride + token_idx * seq_stride + head_idx * head_stride;
  }
  int64_t output_base = (((int64_t)batch_idx * num_heads + head_idx) * num_tokens + token_idx) * head_dim;

  float thread_max = 1e-6f;
  for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
    float v = fabsf(load_to_float(input + input_base + d));
    thread_max = fmaxf(thread_max, v);
  }

  __shared__ float shared_max[256];
  shared_max[threadIdx.x] = thread_max;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      shared_max[threadIdx.x] = fmaxf(shared_max[threadIdx.x], shared_max[threadIdx.x + stride]);
    }
    __syncthreads();
  }
  float row_scale = shared_max[0] / 7.0f;
  if (threadIdx.x == 0) {
    scale[row] = row_scale;
  }
  __syncthreads();
  float inv_scale = 1.0f / row_scale;
  for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
    float v = load_to_float(input + input_base + d);
    output[output_base + d] = float_to_int4_rn(v * inv_scale);
  }
}

template <typename T>
__global__ void quantize_v_fp8_kernel(
    const T* input,
    uint8_t* output,
    float* scale,
    int batch_size,
    int num_heads,
    int num_tokens,
    int head_dim,
    int tensor_layout,
    int64_t batch_stride,
    int64_t head_stride,
    int64_t seq_stride) {
  int channel = blockIdx.x;
  int total_channels = batch_size * num_heads * head_dim;
  if (channel >= total_channels) {
    return;
  }
  int d_idx = channel % head_dim;
  int tmp = channel / head_dim;
  int head_idx = tmp % num_heads;
  int batch_idx = tmp / num_heads;

  float local_max = 1e-6f;
  for (int s = threadIdx.x; s < num_tokens; s += blockDim.x) {
    int64_t input_base;
    if (tensor_layout == SAGEV2_LAYOUT_HND) {
      input_base = batch_idx * batch_stride + head_idx * head_stride + s * seq_stride + d_idx;
    } else {
      input_base = batch_idx * batch_stride + s * seq_stride + head_idx * head_stride + d_idx;
    }
    local_max = fmaxf(local_max, fabsf(load_to_float(input + input_base)));
  }
  __shared__ float shared_max[256];
  shared_max[threadIdx.x] = local_max;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      shared_max[threadIdx.x] = fmaxf(shared_max[threadIdx.x], shared_max[threadIdx.x + stride]);
    }
    __syncthreads();
  }
  float channel_scale = shared_max[0] / 448.0f;
  if (threadIdx.x == 0) {
    scale[channel] = channel_scale;
  }
  __syncthreads();
  float inv_scale = 1.0f / channel_scale;

  for (int s4 = threadIdx.x * 4; s4 < num_tokens; s4 += blockDim.x * 4) {
    float vals[4] = {0.f, 0.f, 0.f, 0.f};
    for (int i = 0; i < 4; ++i) {
      int s = s4 + i;
      if (s < num_tokens) {
        int64_t input_base;
        if (tensor_layout == SAGEV2_LAYOUT_HND) {
          input_base = batch_idx * batch_stride + head_idx * head_stride + s * seq_stride + d_idx;
        } else {
          input_base = batch_idx * batch_stride + s * seq_stride + head_idx * head_stride + d_idx;
        }
        vals[i] = load_to_float(input + input_base) * inv_scale;
      }
    }
    uint32_t packed;
    floatx4_to_e4m3x4(&packed, vals, vals + 2);
    const uint8_t* packed_bytes = reinterpret_cast<uint8_t*>(&packed);
    for (int i = 0; i < 4; ++i) {
      int s = s4 + i;
      if (s < num_tokens) {
        int64_t out_idx = ((((int64_t)batch_idx * num_heads + head_idx) * num_tokens + s) * head_dim) + d_idx;
        output[out_idx] = packed_bytes[i];
      }
    }
  }
}

template <typename T>
__global__ void attention_forward_kernel(
    SageV2ForwardParams params,
    const int8_t* q_int4,
    const int8_t* k_int4,
    const uint8_t* v_fp8,
    const float* q_scale,
    const float* k_scale,
    const float* v_scale) {
  int q_idx = blockIdx.x;
  int q_head_idx = blockIdx.y;
  int batch_idx = blockIdx.z;

  if (q_idx >= params.qo_len || q_head_idx >= params.num_q_heads || batch_idx >= params.batch_size) {
    return;
  }

  int kv_group = params.num_q_heads / params.num_kv_heads;
  int kv_head_idx = q_head_idx / kv_group;
  int q_row = ((batch_idx * params.num_q_heads + q_head_idx) * params.qo_len) + q_idx;
  int q_base = q_row * params.head_dim;

  float local_max = kNegLarge;
  for (int k_idx = threadIdx.x; k_idx < params.kv_len; k_idx += blockDim.x) {
    if (is_masked(params, batch_idx, q_head_idx, q_idx, k_idx)) {
      continue;
    }
    int k_row = ((batch_idx * params.num_kv_heads + kv_head_idx) * params.kv_len) + k_idx;
    int k_base = k_row * params.head_dim;
    float dot = 0.0f;
    float q_row_scale = q_scale[q_row];
    float k_row_scale = k_scale[k_row];
    for (int d = 0; d < params.head_dim; ++d) {
      dot += static_cast<float>(q_int4[q_base + d]) * static_cast<float>(k_int4[k_base + d]);
    }
    dot *= (q_row_scale * k_row_scale * params.sm_scale);
    local_max = fmaxf(local_max, dot);
  }

  __shared__ float shared_reduce[256];
  shared_reduce[threadIdx.x] = local_max;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      shared_reduce[threadIdx.x] = fmaxf(shared_reduce[threadIdx.x], shared_reduce[threadIdx.x + stride]);
    }
    __syncthreads();
  }
  float max_score = shared_reduce[0];

  float local_sum = 0.0f;
  if (isfinite(max_score)) {
    for (int k_idx = threadIdx.x; k_idx < params.kv_len; k_idx += blockDim.x) {
      if (is_masked(params, batch_idx, q_head_idx, q_idx, k_idx)) {
        continue;
      }
      int k_row = ((batch_idx * params.num_kv_heads + kv_head_idx) * params.kv_len) + k_idx;
      int k_base = k_row * params.head_dim;
      float dot = 0.0f;
      float q_row_scale = q_scale[q_row];
      float k_row_scale = k_scale[k_row];
      for (int d = 0; d < params.head_dim; ++d) {
        dot += static_cast<float>(q_int4[q_base + d]) * static_cast<float>(k_int4[k_base + d]);
      }
      dot *= (q_row_scale * k_row_scale * params.sm_scale);
      local_sum += expf(dot - max_score);
    }
  }

  shared_reduce[threadIdx.x] = local_sum;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      shared_reduce[threadIdx.x] += shared_reduce[threadIdx.x + stride];
    }
    __syncthreads();
  }
  float sum_score = shared_reduce[0];

  if (params.return_lse && threadIdx.x == 0 && params.lse_ptr != nullptr) {
    float* lse = reinterpret_cast<float*>(params.lse_ptr);
    lse[q_row] = isfinite(max_score) ? (logf(sum_score) + max_score) : kNegLarge;
  }

  int d_base = threadIdx.x * 4;
  if (d_base >= params.head_dim) {
    return;
  }

  float accum[4] = {0.f, 0.f, 0.f, 0.f};
  if (isfinite(max_score) && sum_score > 0.0f) {
    for (int k_idx = 0; k_idx < params.kv_len; ++k_idx) {
      if (is_masked(params, batch_idx, q_head_idx, q_idx, k_idx)) {
        continue;
      }
      int k_row = ((batch_idx * params.num_kv_heads + kv_head_idx) * params.kv_len) + k_idx;
      int k_base = k_row * params.head_dim;
      float dot = 0.0f;
      float q_row_scale = q_scale[q_row];
      float k_row_scale = k_scale[k_row];
      for (int d = 0; d < params.head_dim; ++d) {
        dot += static_cast<float>(q_int4[q_base + d]) * static_cast<float>(k_int4[k_base + d]);
      }
      dot *= (q_row_scale * k_row_scale * params.sm_scale);
      float weight = expf(dot - max_score) / sum_score;

      uint32_t packed = 0;
      for (int i = 0; i < 4; ++i) {
        int d_idx = d_base + i;
        if (d_idx < params.head_dim) {
          size_t v_index = ((((size_t)batch_idx * params.num_kv_heads + kv_head_idx) * params.kv_len + k_idx) * params.head_dim) + d_idx;
          reinterpret_cast<uint8_t*>(&packed)[i] = v_fp8[v_index];
        }
      }
      uint32_t half0 = 0;
      uint32_t half1 = 0;
      e4m3x4_to_halfx4(&half0, &half1, &packed);
      float vals01[2];
      float vals23[2];
      unpack_half2_from_uint32_to_float(vals01, half0);
      unpack_half2_from_uint32_to_float(vals23, half1);
      float vals[4] = {vals01[0], vals01[1], vals23[0], vals23[1]};
      for (int i = 0; i < 4; ++i) {
        int d_idx = d_base + i;
        if (d_idx < params.head_dim) {
          size_t scale_idx = (((size_t)batch_idx * params.num_kv_heads + kv_head_idx) * params.head_dim) + d_idx;
          accum[i] += weight * vals[i] * v_scale[scale_idx];
        }
      }
    }
  }

  int64_t out_base;
  if (params.tensor_layout == SAGEV2_LAYOUT_HND) {
    out_base = batch_idx * params.o_batch_stride + q_head_idx * params.o_head_stride + q_idx * params.o_seq_stride;
  } else {
    out_base = batch_idx * params.o_batch_stride + q_idx * params.o_seq_stride + q_head_idx * params.o_head_stride;
  }
  T* out = reinterpret_cast<T*>(params.o_ptr);
  for (int i = 0; i < 4; ++i) {
    int d_idx = d_base + i;
    if (d_idx < params.head_dim) {
      store_from_float(out + out_base + d_idx, accum[i]);
    }
  }
}

}  // namespace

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
    cudaStream_t stream) {
  int total_rows = params.batch_size * num_heads * num_tokens;
  dim3 grid(total_rows);
  dim3 block(256);
  if (params.dtype == SAGEV2_DTYPE_FP16) {
    quantize_qk_int4_kernel<half><<<grid, block, 0, stream>>>(
        reinterpret_cast<const half*>(input), output, scale,
        params.batch_size, num_heads, num_tokens, params.head_dim, params.tensor_layout,
        batch_stride, head_stride, seq_stride);
  } else {
    quantize_qk_int4_kernel<__nv_bfloat16><<<grid, block, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(input), output, scale,
        params.batch_size, num_heads, num_tokens, params.head_dim, params.tensor_layout,
        batch_stride, head_stride, seq_stride);
  }
}

void launch_quantize_v_fp8(
    const SageV2ForwardParams& params,
    const void* input,
    uint8_t* output,
    float* scale,
    cudaStream_t stream) {
  int total_channels = params.batch_size * params.num_kv_heads * params.head_dim;
  dim3 grid(total_channels);
  dim3 block(256);
  if (params.dtype == SAGEV2_DTYPE_FP16) {
    quantize_v_fp8_kernel<half><<<grid, block, 0, stream>>>(
        reinterpret_cast<const half*>(input), output, scale,
        params.batch_size, params.num_kv_heads, params.kv_len, params.head_dim, params.tensor_layout,
        params.v_batch_stride, params.v_head_stride, params.v_seq_stride);
  } else {
    quantize_v_fp8_kernel<__nv_bfloat16><<<grid, block, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(input), output, scale,
        params.batch_size, params.num_kv_heads, params.kv_len, params.head_dim, params.tensor_layout,
        params.v_batch_stride, params.v_head_stride, params.v_seq_stride);
  }
}

void launch_attention_forward(
    const SageV2ForwardParams& params,
    const ForwardWorkspace& workspace,
    cudaStream_t stream) {
  dim3 grid(params.qo_len, params.num_q_heads, params.batch_size);
  dim3 block(256);
  if (params.dtype == SAGEV2_DTYPE_FP16) {
    attention_forward_kernel<half><<<grid, block, 0, stream>>>(
        params, workspace.q_int4, workspace.k_int4, workspace.v_fp8, workspace.q_scale, workspace.k_scale, workspace.v_scale);
  } else {
    attention_forward_kernel<__nv_bfloat16><<<grid, block, 0, stream>>>(
        params, workspace.q_int4, workspace.k_int4, workspace.v_fp8, workspace.q_scale, workspace.k_scale, workspace.v_scale);
  }
}

}  // namespace sagev2
