#include "sagev2_api.h"

#include "sagev2_cuda_check.h"
#include "sagev2_kernels.h"

#include <sstream>
#include <stdexcept>
#include <string>

namespace {

thread_local std::string g_last_error;

void set_error(const std::string& msg) {
  g_last_error = msg;
}

void validate(const SageV2ForwardParams& p) {
  if (!p.q_ptr || !p.k_ptr || !p.v_ptr || !p.o_ptr) {
    throw std::invalid_argument("q_ptr, k_ptr, v_ptr, and o_ptr must be non-null");
  }
  if (p.batch_size <= 0 || p.num_q_heads <= 0 || p.num_kv_heads <= 0 ||
      p.qo_len <= 0 || p.kv_len <= 0 || p.head_dim <= 0) {
    throw std::invalid_argument("all shape fields must be positive");
  }
  if (p.num_q_heads % p.num_kv_heads != 0) {
    throw std::invalid_argument("num_q_heads must be divisible by num_kv_heads");
  }
  if (p.head_dim != 64 && p.head_dim != 128) {
    throw std::invalid_argument("only head_dim 64 and 128 are supported");
  }
  if (p.tensor_layout != SAGEV2_LAYOUT_NHD && p.tensor_layout != SAGEV2_LAYOUT_HND) {
    throw std::invalid_argument("unsupported tensor layout");
  }
  if (p.dtype != SAGEV2_DTYPE_FP16 && p.dtype != SAGEV2_DTYPE_BF16) {
    throw std::invalid_argument("unsupported dtype");
  }
  if (p.mask_num_heads != 0) {
    if (!p.startend_row_indices_ptr) {
      throw std::invalid_argument("mask_num_heads > 0 requires startend_row_indices_ptr");
    }
    if (p.mask_num_heads != 1 && p.mask_num_heads != p.num_kv_heads) {
      throw std::invalid_argument("mask_num_heads must be 1 or num_kv_heads");
    }
    if (p.is_causal) {
      if (p.mask_num_bounds != 1 && p.mask_num_bounds != 2) {
        throw std::invalid_argument("causal startend_row_indices must have 1 or 2 bounds");
      }
    } else {
      if (p.mask_num_bounds != 2 && p.mask_num_bounds != 4) {
        throw std::invalid_argument("non-causal startend_row_indices must have 2 or 4 bounds");
      }
    }
  }
}

size_t dtype_size(const SageV2ForwardParams& p) {
  return p.dtype == SAGEV2_DTYPE_FP16 ? 2 : 2;
}

}  // namespace

extern "C" int sagev2_forward(const SageV2ForwardParams* params) {
  try {
    if (params == nullptr) {
      throw std::invalid_argument("params must be non-null");
    }
    const SageV2ForwardParams& p = *params;
    validate(p);
    g_last_error.clear();

    const size_t q_numel = static_cast<size_t>(p.batch_size) * p.num_q_heads * p.qo_len * p.head_dim;
    const size_t k_numel = static_cast<size_t>(p.batch_size) * p.num_kv_heads * p.kv_len * p.head_dim;
    const size_t v_numel = k_numel;
    const size_t q_scale_numel = static_cast<size_t>(p.batch_size) * p.num_q_heads * p.qo_len;
    const size_t k_scale_numel = static_cast<size_t>(p.batch_size) * p.num_kv_heads * p.kv_len;
    const size_t v_scale_numel = static_cast<size_t>(p.batch_size) * p.num_kv_heads * p.head_dim;

    sagev2::ForwardWorkspace ws{};
    SAGEV2_CUDA_CHECK(cudaMalloc(&ws.q_int4, q_numel * sizeof(int8_t)));
    SAGEV2_CUDA_CHECK(cudaMalloc(&ws.k_int4, k_numel * sizeof(int8_t)));
    SAGEV2_CUDA_CHECK(cudaMalloc(&ws.v_fp8, v_numel * sizeof(uint8_t)));
    SAGEV2_CUDA_CHECK(cudaMalloc(&ws.q_scale, q_scale_numel * sizeof(float)));
    SAGEV2_CUDA_CHECK(cudaMalloc(&ws.k_scale, k_scale_numel * sizeof(float)));
    SAGEV2_CUDA_CHECK(cudaMalloc(&ws.v_scale, v_scale_numel * sizeof(float)));

    try {
      sagev2::launch_quantize_qk_int4(
          p, p.q_ptr, p.num_q_heads, p.qo_len, p.q_batch_stride, p.q_head_stride, p.q_seq_stride,
          ws.q_int4, ws.q_scale, p.stream);
      sagev2::launch_quantize_qk_int4(
          p, p.k_ptr, p.num_kv_heads, p.kv_len, p.k_batch_stride, p.k_head_stride, p.k_seq_stride,
          ws.k_int4, ws.k_scale, p.stream);
      sagev2::launch_quantize_v_fp8(p, p.v_ptr, ws.v_fp8, ws.v_scale, p.stream);
      sagev2::launch_attention_forward(p, ws, p.stream);
      SAGEV2_CUDA_CHECK(cudaGetLastError());
    } catch (...) {
      cudaFree(ws.q_int4);
      cudaFree(ws.k_int4);
      cudaFree(ws.v_fp8);
      cudaFree(ws.q_scale);
      cudaFree(ws.k_scale);
      cudaFree(ws.v_scale);
      throw;
    }

    SAGEV2_CUDA_CHECK(cudaFree(ws.q_int4));
    SAGEV2_CUDA_CHECK(cudaFree(ws.k_int4));
    SAGEV2_CUDA_CHECK(cudaFree(ws.v_fp8));
    SAGEV2_CUDA_CHECK(cudaFree(ws.q_scale));
    SAGEV2_CUDA_CHECK(cudaFree(ws.k_scale));
    SAGEV2_CUDA_CHECK(cudaFree(ws.v_scale));
    return SAGEV2_STATUS_SUCCESS;
  } catch (const std::invalid_argument& e) {
    set_error(e.what());
    return SAGEV2_STATUS_INVALID_ARGUMENT;
  } catch (const std::runtime_error& e) {
    set_error(e.what());
    return SAGEV2_STATUS_RUNTIME_ERROR;
  } catch (const std::exception& e) {
    set_error(e.what());
    return SAGEV2_STATUS_RUNTIME_ERROR;
  } catch (...) {
    set_error("unknown error");
    return SAGEV2_STATUS_RUNTIME_ERROR;
  }
}

extern "C" const char* sagev2_get_last_error(void) {
  return g_last_error.c_str();
}
