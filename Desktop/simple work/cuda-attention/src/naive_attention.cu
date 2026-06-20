#include "attention.cuh"

#include <cuda_runtime.h>

#include <cmath>
#include <stdexcept>

namespace cuda_attention {

namespace {

__global__ void qk_kernel(const float* __restrict__ q,
                         const float* __restrict__ k,
                         float* __restrict__ scores,
                         int sequence,
                         int dim,
                         float scale) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  const int row = blockIdx.y * blockDim.y + threadIdx.y;
  const int bh = blockIdx.z;

  if (row >= sequence || col >= sequence) {
    return;
  }

  const std::size_t q_base =
      (static_cast<std::size_t>(bh) * sequence + row) * dim;
  const std::size_t k_base =
      (static_cast<std::size_t>(bh) * sequence + col) * dim;

  float dot = 0.0f;
  for (int d = 0; d < dim; ++d) {
    dot += q[q_base + d] * k[k_base + d];
  }

  const std::size_t score_index =
      (static_cast<std::size_t>(bh) * sequence + row) * sequence + col;
  scores[score_index] = dot * scale;
}

__global__ void weighted_value_kernel(const float* __restrict__ probabilities,
                                      const float* __restrict__ v,
                                      float* __restrict__ output,
                                      int sequence,
                                      int dim) {
  const int d = blockIdx.x * blockDim.x + threadIdx.x;
  const int row = blockIdx.y * blockDim.y + threadIdx.y;
  const int bh = blockIdx.z;

  if (row >= sequence || d >= dim) {
    return;
  }

  const std::size_t prob_base =
      (static_cast<std::size_t>(bh) * sequence + row) * sequence;
  float acc = 0.0f;

  for (int col = 0; col < sequence; ++col) {
    const std::size_t v_index =
        (static_cast<std::size_t>(bh) * sequence + col) * dim + d;
    acc += probabilities[prob_base + col] * v[v_index];
  }

  const std::size_t out_index =
      (static_cast<std::size_t>(bh) * sequence + row) * dim + d;
  output[out_index] = acc;
}

}  // namespace

void launch_naive_qk(const float* q,
                     const float* k,
                     float* scores,
                     AttentionShape shape,
                     cudaStream_t stream) {
  validate_shape(shape);
  if (q == nullptr || k == nullptr || scores == nullptr) {
    throw std::invalid_argument("launch_naive_qk received a null pointer");
  }

  const dim3 block(16, 16);
  const dim3 grid((shape.sequence + block.x - 1) / block.x,
                  (shape.sequence + block.y - 1) / block.y,
                  shape.batch * shape.heads);
  const float scale = 1.0f / std::sqrt(static_cast<float>(shape.dim));

  qk_kernel<<<grid, block, 0, stream>>>(q, k, scores, shape.sequence, shape.dim, scale);
  throw_if_cuda_error(cudaGetLastError(), "launch qk_kernel");
}

void launch_weighted_value(const float* probabilities,
                           const float* v,
                           float* output,
                           AttentionShape shape,
                           cudaStream_t stream) {
  validate_shape(shape);
  if (probabilities == nullptr || v == nullptr || output == nullptr) {
    throw std::invalid_argument("launch_weighted_value received a null pointer");
  }

  const dim3 block(16, 16);
  const dim3 grid((shape.dim + block.x - 1) / block.x,
                  (shape.sequence + block.y - 1) / block.y,
                  shape.batch * shape.heads);

  weighted_value_kernel<<<grid, block, 0, stream>>>(
      probabilities, v, output, shape.sequence, shape.dim);
  throw_if_cuda_error(cudaGetLastError(), "launch weighted_value_kernel");
}

void launch_naive_attention(const float* q,
                            const float* k,
                            const float* v,
                            float* output,
                            AttentionShape shape,
                            cudaStream_t stream) {
  validate_shape(shape);
  if (q == nullptr || k == nullptr || v == nullptr || output == nullptr) {
    throw std::invalid_argument("launch_naive_attention received a null pointer");
  }

  float* scores = nullptr;
  const std::size_t bytes = score_element_count(shape) * sizeof(float);
  throw_if_cuda_error(cudaMalloc(&scores, bytes), "allocate naive score matrix");

  try {
    launch_naive_qk(q, k, scores, shape, stream);
    launch_softmax(scores, shape, stream);
    launch_weighted_value(scores, v, output, shape, stream);
  } catch (...) {
    cudaFree(scores);
    throw;
  }

  throw_if_cuda_error(cudaFree(scores), "free naive score matrix");
}

}  // namespace cuda_attention
