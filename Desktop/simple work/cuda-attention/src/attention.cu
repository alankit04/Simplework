#include "attention.cuh"

#include <limits>
#include <stdexcept>
#include <string>

namespace cuda_attention {

namespace {

std::size_t checked_mul(std::size_t lhs, std::size_t rhs, const char* context) {
  if (lhs != 0 && rhs > std::numeric_limits<std::size_t>::max() / lhs) {
    throw std::overflow_error(std::string(context) + " overflows size_t");
  }
  return lhs * rhs;
}

}  // namespace

void throw_if_cuda_error(cudaError_t error, const char* context) {
  if (error != cudaSuccess) {
    throw std::runtime_error(std::string(context) + ": " + cudaGetErrorString(error));
  }
}

void validate_shape(const AttentionShape& shape) {
  if (shape.batch <= 0) {
    throw std::invalid_argument("AttentionShape.batch must be positive");
  }
  if (shape.heads <= 0) {
    throw std::invalid_argument("AttentionShape.heads must be positive");
  }
  if (shape.sequence <= 0) {
    throw std::invalid_argument("AttentionShape.sequence must be positive");
  }
  if (shape.dim <= 0) {
    throw std::invalid_argument("AttentionShape.dim must be positive");
  }

  (void)qkv_element_count(shape);
  (void)score_element_count(shape);
}

std::size_t qkv_element_count(const AttentionShape& shape) {
  std::size_t total = static_cast<std::size_t>(shape.batch);
  total = checked_mul(total, static_cast<std::size_t>(shape.heads), "qkv element count");
  total = checked_mul(total, static_cast<std::size_t>(shape.sequence), "qkv element count");
  total = checked_mul(total, static_cast<std::size_t>(shape.dim), "qkv element count");
  return total;
}

std::size_t score_element_count(const AttentionShape& shape) {
  std::size_t total = static_cast<std::size_t>(shape.batch);
  total = checked_mul(total, static_cast<std::size_t>(shape.heads), "score element count");
  total = checked_mul(total, static_cast<std::size_t>(shape.sequence), "score element count");
  total = checked_mul(total, static_cast<std::size_t>(shape.sequence), "score element count");
  return total;
}

const char* backend_name(AttentionBackend backend) {
  switch (backend) {
    case AttentionBackend::Naive:
      return "naive";
    case AttentionBackend::Tiled:
      return "tiled";
  }
  return "unknown";
}

void attention_forward(const float* q,
                       const float* k,
                       const float* v,
                       float* output,
                       AttentionShape shape,
                       AttentionBackend backend,
                       cudaStream_t stream) {
  if (q == nullptr || k == nullptr || v == nullptr || output == nullptr) {
    throw std::invalid_argument("attention_forward received a null tensor pointer");
  }
  validate_shape(shape);

  switch (backend) {
    case AttentionBackend::Naive:
      launch_naive_attention(q, k, v, output, shape, stream);
      return;
    case AttentionBackend::Tiled:
      launch_tiled_attention(q, k, v, output, shape, stream);
      return;
  }

  throw std::invalid_argument("unknown attention backend");
}

}  // namespace cuda_attention
