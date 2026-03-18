#pragma once

#include <cuda_runtime.h>
#include <sstream>
#include <stdexcept>

#define SAGEV2_CUDA_CHECK(expr)                                                   \
  do {                                                                            \
    cudaError_t _err = (expr);                                                    \
    if (_err != cudaSuccess) {                                                    \
      std::ostringstream _oss;                                                    \
      _oss << "CUDA error at " << __FILE__ << ":" << __LINE__ << " - "           \
           << cudaGetErrorString(_err);                                           \
      throw std::runtime_error(_oss.str());                                       \
    }                                                                             \
  } while (0)
