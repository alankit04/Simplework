#include "attention.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

class DeviceBuffer {
 public:
  explicit DeviceBuffer(std::size_t count) : count_(count) {
    cuda_attention::throw_if_cuda_error(
        cudaMalloc(&ptr_, count_ * sizeof(float)), "allocate DeviceBuffer");
  }

  ~DeviceBuffer() {
    if (ptr_ != nullptr) {
      cudaFree(ptr_);
    }
  }

  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  float* get() { return ptr_; }
  const float* get() const { return ptr_; }

  void copy_from(const std::vector<float>& host) {
    if (host.size() != count_) {
      throw std::runtime_error("copy_from size mismatch");
    }
    cuda_attention::throw_if_cuda_error(
        cudaMemcpy(ptr_, host.data(), count_ * sizeof(float), cudaMemcpyHostToDevice),
        "copy host to device");
  }

  std::vector<float> copy_to_host() const {
    std::vector<float> host(count_);
    cuda_attention::throw_if_cuda_error(
        cudaMemcpy(host.data(), ptr_, count_ * sizeof(float), cudaMemcpyDeviceToHost),
        "copy device to host");
    return host;
  }

 private:
  float* ptr_ = nullptr;
  std::size_t count_ = 0;
};

std::vector<float> make_random(std::size_t count, unsigned seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  std::vector<float> values(count);
  for (float& value : values) {
    value = dist(rng);
  }
  return values;
}

std::size_t qkv_index(cuda_attention::AttentionShape shape,
                      int batch_head,
                      int row,
                      int dim) {
  return (static_cast<std::size_t>(batch_head) * shape.sequence + row) *
             shape.dim +
         dim;
}

std::vector<float> reference_attention(const std::vector<float>& q,
                                       const std::vector<float>& k,
                                       const std::vector<float>& v,
                                       cuda_attention::AttentionShape shape) {
  const int batch_heads = shape.batch * shape.heads;
  std::vector<float> output(cuda_attention::qkv_element_count(shape), 0.0f);
  std::vector<double> scores(shape.sequence);
  const double scale = 1.0 / std::sqrt(static_cast<double>(shape.dim));

  for (int bh = 0; bh < batch_heads; ++bh) {
    for (int row = 0; row < shape.sequence; ++row) {
      double max_score = -std::numeric_limits<double>::infinity();

      for (int col = 0; col < shape.sequence; ++col) {
        double dot = 0.0;
        for (int d = 0; d < shape.dim; ++d) {
          dot += static_cast<double>(q[qkv_index(shape, bh, row, d)]) *
                 static_cast<double>(k[qkv_index(shape, bh, col, d)]);
        }
        scores[col] = dot * scale;
        max_score = std::max(max_score, scores[col]);
      }

      double sum = 0.0;
      for (int col = 0; col < shape.sequence; ++col) {
        scores[col] = std::exp(scores[col] - max_score);
        sum += scores[col];
      }

      for (int d = 0; d < shape.dim; ++d) {
        double acc = 0.0;
        for (int col = 0; col < shape.sequence; ++col) {
          acc += (scores[col] / sum) *
                 static_cast<double>(v[qkv_index(shape, bh, col, d)]);
        }
        output[qkv_index(shape, bh, row, d)] = static_cast<float>(acc);
      }
    }
  }

  return output;
}

void check_close(const std::vector<float>& expected,
                 const std::vector<float>& actual,
                 const std::string& label,
                 float abs_tol,
                 float rel_tol) {
  if (expected.size() != actual.size()) {
    throw std::runtime_error(label + " size mismatch");
  }

  float max_abs = 0.0f;
  float max_rel = 0.0f;
  std::size_t worst = 0;

  for (std::size_t i = 0; i < expected.size(); ++i) {
    const float abs_err = std::fabs(expected[i] - actual[i]);
    const float denom = std::max(std::fabs(expected[i]), 1.0e-6f);
    const float rel_err = abs_err / denom;
    if (abs_err > max_abs) {
      max_abs = abs_err;
      max_rel = rel_err;
      worst = i;
    }
    if (abs_err > abs_tol && rel_err > rel_tol) {
      std::cerr << label << " mismatch at index " << i
                << " expected=" << expected[i]
                << " actual=" << actual[i]
                << " abs_err=" << abs_err
                << " rel_err=" << rel_err << '\n';
      throw std::runtime_error(label + " failed correctness check");
    }
  }

  std::cout << "  " << std::setw(6) << label
            << " max_abs=" << max_abs
            << " max_rel=" << max_rel
            << " worst_index=" << worst << '\n';
}

void run_case(cuda_attention::AttentionShape shape) {
  cuda_attention::validate_shape(shape);
  const std::size_t count = cuda_attention::qkv_element_count(shape);

  std::cout << "case B=" << shape.batch
            << " H=" << shape.heads
            << " N=" << shape.sequence
            << " D=" << shape.dim << '\n';

  const std::vector<float> q = make_random(count, 1001);
  const std::vector<float> k = make_random(count, 2002);
  const std::vector<float> v = make_random(count, 3003);
  const std::vector<float> expected = reference_attention(q, k, v, shape);

  DeviceBuffer q_gpu(count);
  DeviceBuffer k_gpu(count);
  DeviceBuffer v_gpu(count);
  DeviceBuffer out_gpu(count);

  q_gpu.copy_from(q);
  k_gpu.copy_from(k);
  v_gpu.copy_from(v);

  cuda_attention::attention_forward(q_gpu.get(),
                                    k_gpu.get(),
                                    v_gpu.get(),
                                    out_gpu.get(),
                                    shape,
                                    cuda_attention::AttentionBackend::Naive);
  cuda_attention::throw_if_cuda_error(cudaDeviceSynchronize(), "synchronize naive");
  check_close(expected, out_gpu.copy_to_host(), "naive", 2.0e-4f, 2.0e-3f);

  cuda_attention::attention_forward(q_gpu.get(),
                                    k_gpu.get(),
                                    v_gpu.get(),
                                    out_gpu.get(),
                                    shape,
                                    cuda_attention::AttentionBackend::Tiled);
  cuda_attention::throw_if_cuda_error(cudaDeviceSynchronize(), "synchronize tiled");
  check_close(expected, out_gpu.copy_to_host(), "tiled", 4.0e-4f, 4.0e-3f);
}

}  // namespace

int main() {
  try {
    int device_count = 0;
    cuda_attention::throw_if_cuda_error(
        cudaGetDeviceCount(&device_count), "get CUDA device count");
    if (device_count == 0) {
      std::cerr << "No CUDA devices found.\n";
      return 1;
    }

    run_case({1, 1, 16, 8});
    run_case({1, 2, 31, 16});
    run_case({2, 1, 33, 32});
    run_case({1, 1, 64, 64});
    run_case({1, 1, 23, 128});

    std::cout << "All correctness checks passed.\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "test_correctness failed: " << error.what() << '\n';
    return 1;
  }
}
