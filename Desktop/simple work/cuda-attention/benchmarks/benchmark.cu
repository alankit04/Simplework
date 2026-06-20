#include "attention.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <iomanip>
#include <iostream>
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

  void copy_from(const std::vector<float>& host) {
    cuda_attention::throw_if_cuda_error(
        cudaMemcpy(ptr_, host.data(), count_ * sizeof(float), cudaMemcpyHostToDevice),
        "copy host to device");
  }

 private:
  float* ptr_ = nullptr;
  std::size_t count_ = 0;
};

class CudaEvent {
 public:
  CudaEvent() {
    cuda_attention::throw_if_cuda_error(cudaEventCreate(&event_), "create CUDA event");
  }

  ~CudaEvent() {
    if (event_ != nullptr) {
      cudaEventDestroy(event_);
    }
  }

  cudaEvent_t get() const { return event_; }

 private:
  cudaEvent_t event_ = nullptr;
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

int iterations_for_sequence(int sequence) {
  if (sequence <= 512) {
    return 80;
  }
  if (sequence <= 1024) {
    return 40;
  }
  if (sequence <= 2048) {
    return 20;
  }
  return 10;
}

double attention_flops(cuda_attention::AttentionShape shape) {
  const double bh = static_cast<double>(shape.batch) * shape.heads;
  const double n = static_cast<double>(shape.sequence);
  const double d = static_cast<double>(shape.dim);
  return 4.0 * bh * n * n * d;
}

double estimated_bytes(cuda_attention::AttentionShape shape,
                       cuda_attention::AttentionBackend backend) {
  const double bh = static_cast<double>(shape.batch) * shape.heads;
  const double n = static_cast<double>(shape.sequence);
  const double d = static_cast<double>(shape.dim);
  const double bytes_per_float = 4.0;

  if (backend == cuda_attention::AttentionBackend::Naive) {
    const double qk_reads = 2.0 * bh * n * n * d;
    const double score_rw = 4.0 * bh * n * n;
    const double pv_reads = 2.0 * bh * n * n * d;
    const double output_write = bh * n * d;
    return (qk_reads + score_rw + pv_reads + output_write) * bytes_per_float;
  }

  const double streamed_qkv = bh * (2.0 * n * n * d + n * d);
  const double output_write = bh * n * d;
  return (streamed_qkv + output_write) * bytes_per_float;
}

void run_backend(cuda_attention::AttentionBackend backend,
                 DeviceBuffer& q,
                 DeviceBuffer& k,
                 DeviceBuffer& v,
                 DeviceBuffer& out,
                 DeviceBuffer& scores,
                 cuda_attention::AttentionShape shape) {
  if (backend == cuda_attention::AttentionBackend::Naive) {
    cuda_attention::launch_naive_qk(q.get(), k.get(), scores.get(), shape);
    cuda_attention::launch_softmax(scores.get(), shape);
    cuda_attention::launch_weighted_value(scores.get(), v.get(), out.get(), shape);
    return;
  }

  cuda_attention::attention_forward(
      q.get(), k.get(), v.get(), out.get(), shape, backend);
}

float measure_backend(cuda_attention::AttentionBackend backend,
                      DeviceBuffer& q,
                      DeviceBuffer& k,
                      DeviceBuffer& v,
                      DeviceBuffer& out,
                      DeviceBuffer& scores,
                      cuda_attention::AttentionShape shape,
                      int iterations) {
  for (int i = 0; i < 5; ++i) {
    run_backend(backend, q, k, v, out, scores, shape);
  }
  cuda_attention::throw_if_cuda_error(cudaDeviceSynchronize(), "warmup synchronize");

  CudaEvent start;
  CudaEvent stop;
  cuda_attention::throw_if_cuda_error(cudaEventRecord(start.get()), "record start");
  for (int i = 0; i < iterations; ++i) {
    run_backend(backend, q, k, v, out, scores, shape);
  }
  cuda_attention::throw_if_cuda_error(cudaEventRecord(stop.get()), "record stop");
  cuda_attention::throw_if_cuda_error(cudaEventSynchronize(stop.get()), "sync stop");

  float elapsed_ms = 0.0f;
  cuda_attention::throw_if_cuda_error(
      cudaEventElapsedTime(&elapsed_ms, start.get(), stop.get()),
      "measure elapsed time");
  return elapsed_ms / static_cast<float>(iterations);
}

void print_result(cuda_attention::AttentionShape shape,
                  cuda_attention::AttentionBackend backend,
                  float latency_ms) {
  const double seconds = static_cast<double>(latency_ms) / 1000.0;
  const double tflops = attention_flops(shape) / seconds / 1.0e12;
  const double bandwidth_gbs = estimated_bytes(shape, backend) / seconds / 1.0e9;

  std::cout << std::left << std::setw(8) << shape.sequence
            << std::setw(8) << shape.dim
            << std::setw(10) << cuda_attention::backend_name(backend)
            << std::right << std::setw(14) << std::fixed << std::setprecision(3)
            << latency_ms
            << std::setw(14) << std::setprecision(3) << tflops
            << std::setw(16) << std::setprecision(1) << bandwidth_gbs
            << '\n';
}

}  // namespace

int main() {
  try {
    int device = 0;
    cuda_attention::throw_if_cuda_error(cudaSetDevice(device), "set CUDA device");

    cudaDeviceProp prop{};
    cuda_attention::throw_if_cuda_error(
        cudaGetDeviceProperties(&prop, device), "get CUDA device properties");

    std::cout << "CUDA attention benchmark\n";
    std::cout << "GPU: " << prop.name
              << " | CC " << prop.major << "." << prop.minor
              << " | global memory "
              << static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0)
              << " GiB\n";
    std::cout << "Shape: B=1 H=1 D=64, contiguous [B,H,N,D] float32\n\n";

    std::cout << std::left << std::setw(8) << "N"
              << std::setw(8) << "D"
              << std::setw(10) << "backend"
              << std::right << std::setw(14) << "latency ms"
              << std::setw(14) << "TFLOPS"
              << std::setw(16) << "est GB/s"
              << '\n';
    std::cout << std::string(70, '-') << '\n';

    const std::vector<int> sequences = {512, 1024, 2048, 4096};
    for (int sequence : sequences) {
      const cuda_attention::AttentionShape shape{1, 1, sequence, 64};
      const std::size_t count = cuda_attention::qkv_element_count(shape);

      const std::vector<float> q_host = make_random(count, 101);
      const std::vector<float> k_host = make_random(count, 202);
      const std::vector<float> v_host = make_random(count, 303);

      DeviceBuffer q(count);
      DeviceBuffer k(count);
      DeviceBuffer v(count);
      DeviceBuffer out(count);
      DeviceBuffer scores(cuda_attention::score_element_count(shape));

      q.copy_from(q_host);
      k.copy_from(k_host);
      v.copy_from(v_host);

      const int iterations = iterations_for_sequence(sequence);
      const float naive_ms = measure_backend(
          cuda_attention::AttentionBackend::Naive,
          q,
          k,
          v,
          out,
          scores,
          shape,
          iterations);
      print_result(shape, cuda_attention::AttentionBackend::Naive, naive_ms);

      const float tiled_ms = measure_backend(
          cuda_attention::AttentionBackend::Tiled,
          q,
          k,
          v,
          out,
          scores,
          shape,
          iterations);
      print_result(shape, cuda_attention::AttentionBackend::Tiled, tiled_ms);
    }

    return 0;
  } catch (const std::exception& error) {
    std::cerr << "benchmark_attention failed: " << error.what() << '\n';
    return 1;
  }
}
