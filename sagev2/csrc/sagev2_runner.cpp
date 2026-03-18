#include "sagev2_api.h"
#include "sagev2_cuda_check.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

using Manifest = std::unordered_map<std::string, std::string>;

Manifest parse_manifest(const std::string& path) {
  std::ifstream in(path);
  if (!in) {
    throw std::runtime_error("failed to open manifest: " + path);
  }
  Manifest out;
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') {
      continue;
    }
    size_t pos = line.find('=');
    if (pos == std::string::npos) {
      continue;
    }
    out[line.substr(0, pos)] = line.substr(pos + 1);
  }
  return out;
}

template <typename T>
std::vector<T> read_binary(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    throw std::runtime_error("failed to open binary file: " + path);
  }
  in.seekg(0, std::ios::end);
  size_t size = static_cast<size_t>(in.tellg());
  in.seekg(0, std::ios::beg);
  if (size % sizeof(T) != 0) {
    throw std::runtime_error("binary size is not aligned: " + path);
  }
  std::vector<T> out(size / sizeof(T));
  in.read(reinterpret_cast<char*>(out.data()), size);
  return out;
}

template <typename T>
void write_binary(const std::string& path, const std::vector<T>& data) {
  std::ofstream out(path, std::ios::binary);
  if (!out) {
    throw std::runtime_error("failed to open output file: " + path);
  }
  out.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size() * sizeof(T)));
}

int64_t stride_batch(int layout, int num_heads, int seq, int dim) {
  return layout == SAGEV2_LAYOUT_HND ? (int64_t)num_heads * seq * dim : (int64_t)seq * num_heads * dim;
}

int64_t stride_head(int layout, int seq, int dim) {
  return layout == SAGEV2_LAYOUT_HND ? (int64_t)seq * dim : dim;
}

int64_t stride_seq(int layout, int num_heads, int dim) {
  return layout == SAGEV2_LAYOUT_HND ? dim : (int64_t)num_heads * dim;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 2) {
      throw std::runtime_error("usage: sagev2_runner <manifest.txt>");
    }
    Manifest m = parse_manifest(argv[1]);

    int batch = std::stoi(m.at("batch_size"));
    int q_heads = std::stoi(m.at("num_q_heads"));
    int kv_heads = std::stoi(m.at("num_kv_heads"));
    int qo_len = std::stoi(m.at("qo_len"));
    int kv_len = std::stoi(m.at("kv_len"));
    int head_dim = std::stoi(m.at("head_dim"));
    int layout = m.at("tensor_layout") == "HND" ? SAGEV2_LAYOUT_HND : SAGEV2_LAYOUT_NHD;
    int dtype = m.at("dtype") == "bf16" ? SAGEV2_DTYPE_BF16 : SAGEV2_DTYPE_FP16;
    int is_causal = std::stoi(m.at("is_causal"));
    int return_lse = std::stoi(m.at("return_lse"));
    int mask_heads = std::stoi(m.at("mask_num_heads"));
    int mask_bounds = std::stoi(m.at("mask_num_bounds"));
    float sm_scale = std::stof(m.at("sm_scale"));

    std::vector<uint16_t> q = read_binary<uint16_t>(m.at("q_path"));
    std::vector<uint16_t> k = read_binary<uint16_t>(m.at("k_path"));
    std::vector<uint16_t> v = read_binary<uint16_t>(m.at("v_path"));
    std::vector<int32_t> mask;
    if (mask_heads > 0) {
      mask = read_binary<int32_t>(m.at("mask_path"));
    }

    size_t q_numel = static_cast<size_t>(batch) * q_heads * qo_len * head_dim;
    size_t k_numel = static_cast<size_t>(batch) * kv_heads * kv_len * head_dim;
    std::vector<uint16_t> out(q_numel, 0);
    std::vector<float> lse(static_cast<size_t>(batch) * q_heads * qo_len, 0.f);

    uint16_t *q_dev = nullptr, *k_dev = nullptr, *v_dev = nullptr, *o_dev = nullptr;
    float* lse_dev = nullptr;
    int32_t* mask_dev = nullptr;
    SAGEV2_CUDA_CHECK(cudaMalloc(&q_dev, q.size() * sizeof(uint16_t)));
    SAGEV2_CUDA_CHECK(cudaMalloc(&k_dev, k.size() * sizeof(uint16_t)));
    SAGEV2_CUDA_CHECK(cudaMalloc(&v_dev, v.size() * sizeof(uint16_t)));
    SAGEV2_CUDA_CHECK(cudaMalloc(&o_dev, out.size() * sizeof(uint16_t)));
    if (return_lse) {
      SAGEV2_CUDA_CHECK(cudaMalloc(&lse_dev, lse.size() * sizeof(float)));
    }
    if (!mask.empty()) {
      SAGEV2_CUDA_CHECK(cudaMalloc(&mask_dev, mask.size() * sizeof(int32_t)));
    }

    SAGEV2_CUDA_CHECK(cudaMemcpy(q_dev, q.data(), q.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    SAGEV2_CUDA_CHECK(cudaMemcpy(k_dev, k.data(), k.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    SAGEV2_CUDA_CHECK(cudaMemcpy(v_dev, v.data(), v.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    if (!mask.empty()) {
      SAGEV2_CUDA_CHECK(cudaMemcpy(mask_dev, mask.data(), mask.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    }

    SageV2ForwardParams params{};
    params.q_ptr = q_dev;
    params.k_ptr = k_dev;
    params.v_ptr = v_dev;
    params.o_ptr = o_dev;
    params.lse_ptr = lse_dev;
    params.startend_row_indices_ptr = mask_dev;
    params.q_batch_stride = stride_batch(layout, q_heads, qo_len, head_dim);
    params.q_head_stride = stride_head(layout, qo_len, head_dim);
    params.q_seq_stride = stride_seq(layout, q_heads, head_dim);
    params.k_batch_stride = stride_batch(layout, kv_heads, kv_len, head_dim);
    params.k_head_stride = stride_head(layout, kv_len, head_dim);
    params.k_seq_stride = stride_seq(layout, kv_heads, head_dim);
    params.v_batch_stride = stride_batch(layout, kv_heads, kv_len, head_dim);
    params.v_head_stride = stride_head(layout, kv_len, head_dim);
    params.v_seq_stride = stride_seq(layout, kv_heads, head_dim);
    params.o_batch_stride = stride_batch(layout, q_heads, qo_len, head_dim);
    params.o_head_stride = stride_head(layout, qo_len, head_dim);
    params.o_seq_stride = stride_seq(layout, q_heads, head_dim);
    params.batch_size = batch;
    params.num_q_heads = q_heads;
    params.num_kv_heads = kv_heads;
    params.qo_len = qo_len;
    params.kv_len = kv_len;
    params.head_dim = head_dim;
    params.tensor_layout = layout;
    params.dtype = dtype;
    params.is_causal = is_causal;
    params.return_lse = return_lse;
    params.mask_num_heads = mask_heads;
    params.mask_num_bounds = mask_bounds;
    params.sm_scale = sm_scale;
    params.stream = nullptr;

    int status = sagev2_forward(&params);
    if (status != SAGEV2_STATUS_SUCCESS) {
      throw std::runtime_error(sagev2_get_last_error());
    }

    SAGEV2_CUDA_CHECK(cudaMemcpy(out.data(), o_dev, out.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    if (return_lse) {
      SAGEV2_CUDA_CHECK(cudaMemcpy(lse.data(), lse_dev, lse.size() * sizeof(float), cudaMemcpyDeviceToHost));
    }
    write_binary(m.at("out_path"), out);
    if (return_lse) {
      write_binary(m.at("lse_path"), lse);
    }

    cudaFree(q_dev);
    cudaFree(k_dev);
    cudaFree(v_dev);
    cudaFree(o_dev);
    cudaFree(lse_dev);
    cudaFree(mask_dev);
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}
