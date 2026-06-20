# CUDA Scaled Dot-Product Attention

Pure C++/CUDA implementation of:

```text
softmax(QK^T / sqrt(d_k)) V
```

The project contains two complete GPU paths:

- `naive`: materializes the `QK^T` score matrix, applies a numerically stable softmax, then multiplies by `V`.
- `tiled`: streams `K` and `V` tiles through shared memory and performs online softmax inside one CUDA kernel.

There is no Python, PyTorch, binding layer, or generated extension code in this version.

## Layout

```text
cuda-attention/
├── src/
│   ├── attention.cuh
│   ├── attention.cu
│   ├── naive_attention.cu
│   ├── softmax.cu
│   └── tiled_attention.cu
├── tests/
│   └── test_correctness.cu
├── benchmarks/
│   └── benchmark.cu
├── CMakeLists.txt
└── README.md
```

## Build

Requires an NVIDIA GPU, CUDA toolkit, and CMake with CUDA language support.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

Run correctness checks:

```bash
ctest --test-dir build --output-on-failure
```

Run benchmarks:

```bash
./build/benchmark_attention
```

## Kernel Architecture

Naive path:

```text
Q [B,H,N,D] x K^T [B,H,D,N]
        |
        v
scores [B,H,N,N]  -- stable row softmax --> probabilities [B,H,N,N]
        |
        v
probabilities x V [B,H,N,D] --> output [B,H,N,D]
```

Tiled online-softmax path:

```text
one CUDA block = one query row

global Q row --------------------+
                                 v
                           shared Q[dim]

for each tile of keys:
  global K tile --> shared K[tile, dim + pad]
  global V tile --> shared V[tile, dim + pad]
                      |
                      v
             scores = Q dot K_tile
                      |
                      v
       online max/sum update and output accumulator

final output = accumulator / online_softmax_sum
```

The shared-memory row stride is padded by one float (`dim + 1`) for `K` and `V` tiles. That avoids the worst bank-conflict pattern when common head dimensions such as 64 or 128 align perfectly with the 32-bank shared-memory layout.

## What This Uses

- Thread/block/grid indexing for `QK^T` and `PV`.
- Global memory baseline for comparison.
- Shared-memory tiling for the optimized path.
- `__syncthreads()` around cooperative tile loads and score production.
- Numerically stable row softmax in `softmax.cu`.
- Online softmax in `tiled_attention.cu`, so the optimized kernel does not write the score matrix to global memory.

## Benchmark Table

The benchmark binary prints a hardware-specific table. This environment has not produced CUDA numbers unless `./build/benchmark_attention` has been run on an NVIDIA GPU.

Hardware:

```text
GPU: printed by benchmark_attention
Precision: float32
Shape: B=1, H=1, D=64
Layout: contiguous [B,H,N,D]
```

| N | D | Backend | Latency ms | TFLOPS | Estimated GB/s |
|---:|---:|:---|---:|---:|---:|
| 512 | 64 | naive | run benchmark | run benchmark | run benchmark |
| 512 | 64 | tiled | run benchmark | run benchmark | run benchmark |
| 1024 | 64 | naive | run benchmark | run benchmark | run benchmark |
| 1024 | 64 | tiled | run benchmark | run benchmark | run benchmark |
| 2048 | 64 | naive | run benchmark | run benchmark | run benchmark |
| 2048 | 64 | tiled | run benchmark | run benchmark | run benchmark |
| 4096 | 64 | naive | run benchmark | run benchmark | run benchmark |
| 4096 | 64 | tiled | run benchmark | run benchmark | run benchmark |

## Comparison To FlashAttention

FlashAttention also avoids materializing the full `N x N` attention matrix and uses online softmax to preserve numerical stability while streaming blocks through SRAM/shared memory. This project implements the same central idea in a compact teaching kernel:

- It tiles over keys and values.
- It keeps the running row maximum, normalization sum, and output accumulator.
- It writes only the final output to global memory.

Major differences from production FlashAttention:

- This implementation targets float32 only.
- It handles one query row per CUDA block rather than using a more sophisticated block layout over rows and columns.
- It does not use tensor cores, warp-specialized reductions, causal masking, dropout, or mixed precision.
- It prioritizes readable kernel mechanics over maximum occupancy and architecture-specific scheduling.

## Notes

The tiled backend supports head dimensions up to 256, which covers common attention head sizes such as 64 and 128. Inputs and outputs are contiguous float32 tensors laid out as `[batch, heads, sequence, dim]`.
