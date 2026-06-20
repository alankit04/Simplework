#include "attention.cuh"

#include <cuda_runtime.h>
#include <math_constants.h>

#include <cmath>
#include <stdexcept>

namespace cuda_attention {

namespace {

template <int TileKeys>
__global__ void tiled_online_attention_kernel(const float* __restrict__ q,
                                              const float* __restrict__ k,
                                              const float* __restrict__ v,
                                              float* __restrict__ output,
                                              int sequence,
                                              int dim,
                                              float scale) {
  extern __shared__ float shared[];

  const int query = blockIdx.x;
  const int bh = blockIdx.y;
  const int tid = threadIdx.x;
  const int shared_stride = dim + 1;

  float* q_tile = shared;
  float* k_tile = q_tile + dim;
  float* v_tile = k_tile + TileKeys * shared_stride;
  float* scores = v_tile + TileKeys * shared_stride;
  float* state = scores + TileKeys;

  float& row_max = state[0];
  float& row_sum = state[1];
  float& alpha = state[2];
  float& next_max = state[3];

  const std::size_t q_base =
      (static_cast<std::size_t>(bh) * sequence + query) * dim;

  for (int d = tid; d < dim; d += blockDim.x) {
    q_tile[d] = q[q_base + d];
  }

  if (tid == 0) {
    row_max = -CUDART_INF_F;
    row_sum = 0.0f;
    alpha = 0.0f;
    next_max = -CUDART_INF_F;
  }

  float acc = 0.0f;
  __syncthreads();

  for (int tile_start = 0; tile_start < sequence; tile_start += TileKeys) {
    const int remaining = sequence - tile_start;
    const int tile_count = remaining < TileKeys ? remaining : TileKeys;
    const int values_to_load = tile_count * dim;

    for (int idx = tid; idx < values_to_load; idx += blockDim.x) {
      const int key_local = idx / dim;
      const int d = idx - key_local * dim;
      const int key_global = tile_start + key_local;
      const std::size_t src =
          (static_cast<std::size_t>(bh) * sequence + key_global) * dim + d;
      const int dst = key_local * shared_stride + d;
      k_tile[dst] = k[src];
      v_tile[dst] = v[src];
    }
    __syncthreads();

    if (tid < tile_count) {
      float dot = 0.0f;
      const int key_offset = tid * shared_stride;
      for (int d = 0; d < dim; ++d) {
        dot += q_tile[d] * k_tile[key_offset + d];
      }
      scores[tid] = dot * scale;
    }
    __syncthreads();

    if (tid == 0) {
      float tile_max = -CUDART_INF_F;
      for (int key = 0; key < tile_count; ++key) {
        tile_max = fmaxf(tile_max, scores[key]);
      }

      const float old_max = row_max;
      const float old_sum = row_sum;
      next_max = fmaxf(old_max, tile_max);
      alpha = old_sum == 0.0f ? 0.0f : expf(old_max - next_max);

      float tile_sum = 0.0f;
      for (int key = 0; key < tile_count; ++key) {
        tile_sum += expf(scores[key] - next_max);
      }

      row_sum = old_sum * alpha + tile_sum;
      row_max = next_max;
    }
    __syncthreads();

    if (tid < dim) {
      float tile_acc = 0.0f;
      for (int key = 0; key < tile_count; ++key) {
        const float weight = expf(scores[key] - next_max);
        tile_acc += weight * v_tile[key * shared_stride + tid];
      }
      acc = acc * alpha + tile_acc;
    }
    __syncthreads();
  }

  if (tid < dim) {
    const std::size_t out =
        (static_cast<std::size_t>(bh) * sequence + query) * dim + tid;
    output[out] = acc / row_sum;
  }
}

template <int TileKeys>
void launch_tiled_attention_with_tile(const float* q,
                                      const float* k,
                                      const float* v,
                                      float* output,
                                      AttentionShape shape,
                                      cudaStream_t stream) {
  const int threads = 256;
  const int shared_stride = shape.dim + 1;
  const std::size_t shared_floats =
      static_cast<std::size_t>(shape.dim) +
      2ULL * TileKeys * static_cast<std::size_t>(shared_stride) +
      TileKeys + 4;
  const std::size_t shared_bytes = shared_floats * sizeof(float);
  const dim3 grid(shape.sequence, shape.batch * shape.heads);
  const float scale = 1.0f / std::sqrt(static_cast<float>(shape.dim));

  tiled_online_attention_kernel<TileKeys><<<grid, threads, shared_bytes, stream>>>(
      q, k, v, output, shape.sequence, shape.dim, scale);
  throw_if_cuda_error(cudaGetLastError(), "launch tiled_online_attention_kernel");
}

}  // namespace

void launch_tiled_attention(const float* q,
                            const float* k,
                            const float* v,
                            float* output,
                            AttentionShape shape,
                            cudaStream_t stream) {
  validate_shape(shape);
  if (q == nullptr || k == nullptr || v == nullptr || output == nullptr) {
    throw std::invalid_argument("launch_tiled_attention received a null pointer");
  }
  if (shape.dim > kMaxTiledHeadDim) {
    throw std::invalid_argument("tiled backend supports head dimension up to 256");
  }

  if (shape.dim <= 128) {
    launch_tiled_attention_with_tile<32>(q, k, v, output, shape, stream);
  } else {
    launch_tiled_attention_with_tile<16>(q, k, v, output, shape, stream);
  }
}

}  // namespace cuda_attention
