# Zenuro Benchmarks

## Hardware Environment
- **OS:** Windows
- **CPU:** AMD Ryzen 7 7435HS
- **GPU (detected via `wgpu`):** NVIDIA GeForce RTX 4060 Laptop GPU (Vulkan / Dx12 / GL)

## `zenuro-tensor` Criterion Baseline (`f64`, CPU)

Command:
```bash
cargo bench -p zenuro-tensor --bench tensor_bench -- --warm-up-time 1 --measurement-time 1 --noplot
```

| Benchmark | Mean Time |
| --- | --- |
| `tensor_matmul/16` (`16x16 @ 16x16`) | `1.8275 µs` |
| `tensor_matmul/64` (`64x64 @ 64x64`) | `46.386 µs` |
| `tensor_matmul/128` (`128x128 @ 128x128`) | `353.73 µs` |
| `tensor_broadcast_add_128x128` (`[128, 128] + [1, 128]`) | `45.426 µs` |

## T8.1 CPU `matmul` Optimization (`f64`, `zenuro-math` Blocking + `rayon`)

Tuning cache-blocked (`BLOCK = 32`) + `rayon::par_chunks_mut` threshold (`m * k * n >= 128^3`) against an un-tuned `BLOCK = 64, threshold = 64^3` configuration (measured on the same thermal/clock state, with `tensor_broadcast_add_128x128` unchanged at `~102.2 µs` as a control):

Command:
```bash
cargo bench --manifest-path Zenuro/Cargo.toml -p zenuro-tensor --bench tensor_bench -- --warm-up-time 1 --measurement-time 1 --noplot
```

| Benchmark | Before (`BLOCK=64, 64^3`) | After (`BLOCK=32, 128^3`) | Change |
| --- | --- | --- | --- |
| `tensor_matmul/16` | `3.6730 µs` | `2.8880 µs` | `-41.0%` |
| `tensor_matmul/64` | `125.95 µs` | `96.773 µs` | `-17.5%` |
| `tensor_matmul/128` | `708.62 µs` | `585.78 µs` | `-17.3%` |
| `tensor_matmul/256` | — | `2.3458 ms` | baseline for 256 |

## T8.4 CPU vs GPU Matmul (`f32`, `zenuro-gpu`)

Command:
```bash
cargo bench --manifest-path Zenuro/Cargo.toml -p zenuro-gpu --bench gpu_bench -- --warm-up-time 1 --measurement-time 1 --noplot
```

| Matrix Size (`N x N`) | CPU (`CpuBackend`) | GPU (`WgpuBackend` + upload/readback) | GPU (`gpu_kernel_only`, resident buffers) |
| --- | --- | --- | --- |
| `128 x 128` | `396.03 µs` | `2.0562 ms` | `265.77 µs` |
| `256 x 256` | `2.8961 ms` | `2.5114 ms` | `296.74 µs` |
| `512 x 512` | `22.000 ms` | `3.1788 ms` | `471.74 µs` |

Observations:
- At `128 x 128`, host-to-GPU upload and readback latency dominates (`2.0562 ms` vs `396.03 µs` CPU), even though the compute shader itself finishes in `265.77 µs`.
- Crossover occurs below `256 x 256` even with full host transfer (`2.5114 ms` GPU vs `2.8961 ms` CPU).
- At `512 x 512`, `WgpuBackend` is **~6.92x faster** end-to-end with transfer (`3.1788 ms` vs `22.000 ms`) and **~46.6x faster** kernel-only (`471.74 µs` vs `22.000 ms`).

## `zenuro-data` Readers (`data_bench`)

Command:
```bash
cargo bench --manifest-path Zenuro/Cargo.toml -p zenuro-data --bench data_bench -- --warm-up-time 1 --measurement-time 1 --noplot
```

| Benchmark | Mean Time | Notes |
| --- | --- | --- |
| `csv_5k_rows/zenuro_own_csv/5000` | `4.9483 ms` | Full table parse + cell type inference (`i64`/`f64`/`bool`/`Text`) |
| `csv_5k_rows/external_csv_crate/5000` | `1.3493 ms` | Raw string record iteration with `csv` crate |
| `npy_512x512_f32` | `303.83 µs` | `512 x 512` `f32` (262,144 elements) `.npy` header + payload decode |

## S9 Inference Throughput (`infer_bench`, `f64`, CPU)

Command:
```bash
cargo bench --manifest-path Zenuro/Cargo.toml -p zenuro-infer --bench infer_bench -- --warm-up-time 1 --measurement-time 1 --noplot
```

| Benchmark (`64 -> 128 -> 10` MLP) | Mean Time | Throughput (approx.) |
| --- | --- | --- |
| `infer_mlp_64_128_10/1` | `22.367 µs` | `~44.7k samples/s` |
| `infer_mlp_64_128_10/32` | `102.38 µs` | `~312.6k samples/s` |
| `infer_mlp_64_128_10/128` | `374.76 µs` | `~341.6k samples/s` |

## S11 `int8` Quantized vs `f64` Linear Inference (`quant_bench`, CPU)

Command:
```bash
cargo bench --manifest-path Zenuro/Cargo.toml -p zenuro-quant --bench quant_bench -- --warm-up-time 1 --measurement-time 1 --noplot
```

| Benchmark (`[32, 128] @ [128, 64]`) | Mean Time | Notes |
| --- | --- | --- |
| `linear_f64_32x128_64` | `69.112 µs` | `f64` weights (64 KiB) |
| `linear_int8_32x128_64` | `61.565 µs` | `int8` symmetric weights (~8 KiB + scale, ~10.9% faster) |

## Autograd, Neural Net, Transformer KV-Cache & Classic ML Benchmarks

Measured with Criterion (`--warm-up-time 1 --measurement-time 1 --noplot`):

| Crate & Benchmark | Mean Time | Notes |
| --- | --- | --- |
| `zenuro-autograd` (`autograd_forward_backward/32`) | `156.06 µs` | `[32, 32]` forward tanh + MSE + backward |
| `zenuro-autograd` (`autograd_forward_backward/128`) | `1.5251 ms` | `[32, 128]` forward tanh + MSE + backward |
| `zenuro-nn` (`nn_mlp_forward/16`) | `483.83 µs` | `64 -> 256 -> 64` `GELU` MLP (`no_grad`, batch 16) |
| `zenuro-nn` (`nn_mlp_forward/64`) | `1.6374 ms` | `64 -> 256 -> 64` `GELU` MLP (`no_grad`, batch 64) |
| `zenuro-transformer` (`transformer_generate_24_tokens/uncached`) | `38.933 ms` | 2-layer `d_model=32` `SmallLanguageModel`, full recompute |
| `zenuro-transformer` (`transformer_generate_24_tokens/kv_cached`) | `18.671 ms` | Incremental `KvCache` (`~2.09x` faster) |
| `zenuro-classic` (`linear_regression_closed_form_256x8`) | `25.595 µs` | Closed-form fit + predict on `256 x 8` |
| `zenuro-classic` (`kmeans_k4_256x8`) | `74.673 µs` | 4-cluster K-Means (15 max iters) on `256 x 8` |
