# Zenuro Numerical Design & Semantics

## Array & Tensor Types
- **Scalar:** `0`-D scalar operations and `f32`/`f64` `DType` primitives (`zenuro-core`).
- **Vector / Matrix (`zenuro-math`):** Contiguous row-major slices, BLAS-style `dot`, `norm_l1`, `norm_l2`, `axpy`, `transpose`, cache-blocked `rayon` `matmul`, LU/solve/inverse.
- **Tensor (`zenuro-tensor`):** N-dimensional row-major shape & strides, view-preserving reshape/transpose where contiguous, NumPy-style broadcasting rules, reductions along axes, batched matmul, and `Device` (`Auto`, `Cpu`, `Gpu(index)`).

## Supported DTypes (`zenuro-core`)
- Primary training & autograd reference dtype: `DType::F64` (`Tolerance::F64_DEFAULT`: `atol = 1e-10`, `rtol = 1e-8`).
- Accelerated/interchange & GPU compute dtype: `DType::F32` (`Tolerance::F32_DEFAULT`: `atol = 1e-5`, `rtol = 1e-4`).
- Integer/index dtypes: `DType::I64`, `DType::U8`, `DType::Bool` (plus `DType::I32` where needed by inference/quantization).

## Error & NaN Policy
- No panics on invalid shapes, broadcast mismatches, out-of-bounds axes/indices, or unavailable devices: all fallible operations return `zenuro_core::Result<T>`.
- Finite-difference `gradcheck` verifies every differentiable op against analytical reverse-mode gradients within configured `Tolerance`.
