cmake_minimum_required(VERSION 3.24)

project(cuda_attention LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

set(CMAKE_CUDA_ARCHITECTURES "70;75;80;86;89;90" CACHE STRING
    "CUDA GPU architectures to build for")

add_library(cuda_attention STATIC
    src/attention.cu
    src/naive_attention.cu
    src/softmax.cu
    src/tiled_attention.cu
)

target_include_directories(cuda_attention PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_compile_options(cuda_attention PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math>
    $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>
)

set_target_properties(cuda_attention PROPERTIES
    CUDA_SEPARABLE_COMPILATION OFF
    POSITION_INDEPENDENT_CODE ON
)

enable_testing()

add_executable(test_correctness tests/test_correctness.cu)
target_link_libraries(test_correctness PRIVATE cuda_attention)
target_compile_options(test_correctness PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math>
)
add_test(NAME correctness COMMAND test_correctness)

add_executable(benchmark_attention benchmarks/benchmark.cu)
target_link_libraries(benchmark_attention PRIVATE cuda_attention)
target_compile_options(benchmark_attention PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math>
)
