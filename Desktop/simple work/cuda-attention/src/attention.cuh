#pragma once

#include <cuda_runtime.h>

#include <cstddef>

namespace cuda_attention {

enum class AttentionBackend {
  Naive = 0,
  Tiled = 1,
};

struct AttentionShape {
  int batch;
  int heads;
  int sequence;
  int dim;
};

constexpr int kMaxTiledHeadDim = 256;

void throw_if_cuda_error(cudaError_t error, const char* context);

void validate_shape(const AttentionShape& shape);

std::size_t qkv_element_count(const AttentionShape& shape);
std::size_t score_element_count(const AttentionShape& shape);

const char* backend_name(AttentionBackend backend);

void launch_naive_qk(const float* q,
                     const float* k,
                     float* scores,
                     AttentionShape shape,
                     cudaStream_t stream = 0);

void launch_softmax(float* scores,
                    AttentionShape shape,
                    cudaStream_t stream = 0);

void launch_weighted_value(const float* probabilities,
                           const float* v,
                           float* output,
                           AttentionShape shape,
                           cudaStream_t stream = 0);

void launch_naive_attention(const float* q,
                            const float* k,
                            const float* v,
                            float* output,
                            AttentionShape shape,
                            cudaStream_t stream = 0);

void launch_tiled_attention(const float* q,
                            const float* k,
                            const float* v,
                            float* output,
                            AttentionShape shape,
                            cudaStream_t stream = 0);

void attention_forward(const float* q,
                       const float* k,
                       const float* v,
                       float* output,
                       AttentionShape shape,
                       AttentionBackend backend,
                       cudaStream_t stream = 0);

}  // namespace cuda_attention
