# ADR 005: Backend Abstraction & GPU Stack (`wgpu` WGSL Compute)

## Decision
1. Define a `Backend` trait in `zenuro-gpu` with a deterministic `CpuBackend` reference implementation and a hardware `WgpuBackend` implementation.
2. Use `wgpu` (`24.0`) with WGSL compute shaders (`f32` storage buffers) for the GPU prototype (`add`, `sub`, `mul`, `div`, `sum`, `max`, `matmul`, `softmax`), rather than CUDA-only (`cudarc`) or experimental multi-backend DSLs (`cubecl`).

## Rationale
- `wgpu` is already in Zenuro's dependency tree (`zenuro-tensor` device discovery) and supports Vulkan, DirectX 12, and Metal cross-platform without requiring a local CUDA Toolkit installation.
- WGSL natively supports `f32` across all desktop/laptop GPUs (whereas `SHADER_F64` is optional/disabled on many drivers).
- `CpuBackend` remains the single source of truth; every `WgpuBackend` op is validated against `CpuBackend` within `Tolerance::F32_DEFAULT`.
