#include "attention.cuh"

#include <cuda_runtime.h>
#include <math_constants.h>

#include <stdexcept>

namespace cuda_attention {

namespace {

__global__ void stable_softmax_kernel(float* scores, int rows, int sequence) {
  extern __shared__ float scratch[];

  float* max_values = scratch;
  float* sums = scratch + blockDim.x;

  const int row = blockIdx.x;
  const int tid = threadIdx.x;

  if (row >= rows) {
    return;
  }

  const std::size_t row_base = static_cast<std::size_t>(row) * sequence;

  float local_max = -CUDART_INF_F;
  for (int col = tid; col < sequence; col += blockDim.x) {
    local_max = fmaxf(local_max, scores[row_base + col]);
  }
  max_values[tid] = local_max;
  __syncthreads();

  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      max_values[tid] = fmaxf(max_values[tid], max_values[tid + stride]);
    }
    __syncthreads();
  }

  const float row_max = max_values[0];

  float local_sum = 0.0f;
  for (int col = tid; col < sequence; col += blockDim.x) {
    const float shifted = expf(scores[row_base + col] - row_max);
    scores[row_base + col] = shifted;
    local_sum += shifted;
  }
  sums[tid] = local_sum;
  __syncthreads();

  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      sums[tid] += sums[tid + stride];
    }
    __syncthreads();
  }

  const float inv_sum = 1.0f / sums[0];
  for (int col = tid; col < sequence; col += blockDim.x) {
    scores[row_base + col] *= inv_sum;
  }
}

}  // namespace

void launch_softmax(float* scores, AttentionShape shape, cudaStream_t stream) {
  validate_shape(shape);
  if (scores == nullptr) {
    throw std::invalid_argument("launch_softmax received a null pointer");
  }

  const int rows = shape.batch * shape.heads * shape.sequence;
  const int threads = 256;
  const std::size_t shared_bytes = 2 * threads * sizeof(float);

  stable_softmax_kernel<<<rows, threads, shared_bytes, stream>>>(
      scores, rows, shape.sequence);
  throw_if_cuda_error(cudaGetLastError(), "launch stable_softmax_kernel");
}

}  // namespace cuda_attention
