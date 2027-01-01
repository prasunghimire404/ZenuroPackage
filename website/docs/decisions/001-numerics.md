# ADR 001: Numerics, Row-Major Layout & Floating-Point Tolerance Policy

## Decision
1. Standardize on row-major (`C`-order) storage and stride semantics across `zenuro-math` and `zenuro-tensor`.
2. Start with `f64` for deterministic CPU autograd/numerical precision and `f32` for GPU kernels (`zenuro-gpu`) and compact model interchange.
3. Enforce explicit `Tolerance` (`atol` + `rtol`: `|a - b| <= atol + rtol * |b|`) in all numerical parity tests and finite-difference gradient checks.

## Rationale
- Row-major matches Rust slice indexing, NumPy/PyTorch conventions, and Safetensors byte layout.
- Dual `f64` CPU reference + `f32` GPU parity prevents subtle finite-difference noise in autograd validation while supporting hardware WGSL shaders universally.
