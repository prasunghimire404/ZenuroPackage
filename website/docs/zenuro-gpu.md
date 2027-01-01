# `zenuro-gpu`

**Path:** [`Zenuro/crates/zenuro-gpu`](../Zenuro/crates/zenuro-gpu)

`zenuro-gpu` defines Zenuro's backend abstraction (`Backend` trait), the `CpuBackend` reference implementation, GPU buffer management (`GpuBuffer`), and `WgpuBackend` executing WGSL compute shaders on Vulkan, DirectX 12, Metal, or OpenGL via `wgpu`.

See [ADR 005: Backend Abstraction & GPU Stack](decisions/005-gpu-backend.md) for stack rationale.

---

## Backend Abstraction (`Backend`)

All compute backends implement the same `f32` operation trait defined in [`backend.rs`](../Zenuro/crates/zenuro-gpu/src/backend.rs):

- `name(&self) -> &str`
- `add(&self, a: &[f32], b: &[f32]) -> Result<Vec<f32>>`
- `sub(&self, a: &[f32], b: &[f32]) -> Result<Vec<f32>>`
- `mul(&self, a: &[f32], b: &[f32]) -> Result<Vec<f32>>`
- `div(&self, a: &[f32], b: &[f32]) -> Result<Vec<f32>>`
- `sum(&self, a: &[f32]) -> Result<f32>`
- `max(&self, a: &[f32]) -> Result<f32>`
- `matmul(&self, a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Result<Vec<f32>>`
- `softmax(&self, a: &[f32], rows: usize, cols: usize) -> Result<Vec<f32>>`

`CpuBackend` serves as the deterministic reference implementation used to validate GPU kernels within `Tolerance::F32_DEFAULT` (`atol: 1e-5`, `rtol: 1e-4`).

---

## `GpuBuffer` and `WgpuBackend`

- **`GpuBuffer`** ([`buffer.rs`](../Zenuro/crates/zenuro-gpu/src/buffer.rs)):
  - `GpuBuffer::from_slice(device, queue, data: &[f32]) -> Result<Self>` — allocates a `STORAGE | COPY_SRC | COPY_DST` buffer and uploads host data.
  - `GpuBuffer::zeros(device, queue, len: usize) -> Result<Self>` — allocates device storage without initial upload.
  - `len(&self) -> usize`, `is_empty(&self) -> bool`
  - `to_vec(&self) -> Result<Vec<f32>>` — copies to a staging `MAP_READ` buffer, waits on the device, and returns host `Vec<f32>`.
- **`WgpuBackend`** ([`wgpu_backend.rs`](../Zenuro/crates/zenuro-gpu/src/wgpu_backend.rs)):
  - `WgpuBackend::new(gpu_index: usize) -> Result<Self>` — enumerates non-CPU `wgpu` adapters and initializes compute pipelines (`ELEMENTWISE_WGSL`, `REDUCE_WGSL`, `MATMUL_WGSL`, `SOFTMAX_WGSL`). Returns `Error::DeviceUnavailable` if no matching GPU adapter exists.
  - `upload(&self, data: &[f32]) -> Result<GpuBuffer>`
  - `alloc_zeros(&self, len: usize) -> Result<GpuBuffer>`
  - Buffer-level kernels (keep tensors resident on GPU without per-op host readback):
    - `elementwise_buf(&self, a: &GpuBuffer, b: &GpuBuffer, op: u32) -> Result<GpuBuffer>` (`0=add, 1=sub, 2=mul, 3=div`)
    - `reduce_buf(&self, input: &GpuBuffer, op: u32) -> Result<f32>` (`0=sum, 1=max`, iterative 256-thread workgroup tree reduction)
    - `matmul_buf(&self, a: &GpuBuffer, b: &GpuBuffer, m: usize, k: usize, n: usize) -> Result<GpuBuffer>` (`16x16` workgroup dispatch)
    - `softmax_buf(&self, input: &GpuBuffer, rows: usize, cols: usize) -> Result<GpuBuffer>` (numerically stable row-wise `exp(x - max) / sum`)

---

## Usage Example

```rust
use zenuro_gpu::{Backend, CpuBackend, WgpuBackend};

fn main() -> zenuro_core::Result<()> {
    let cpu = CpuBackend::new();
    let gpu = WgpuBackend::new(0)?;

    let a = vec![1.0f32, 2.0, 3.0, 4.0];
    let b = vec![5.0f32, 6.0, 7.0, 8.0];

    let c_cpu = cpu.matmul(&a, &b, 2, 2, 2)?;
    let c_gpu = gpu.matmul(&a, &b, 2, 2, 2)?;
    assert_eq!(c_cpu, c_gpu);

    // Keep intermediate results resident on GPU with buffer ops:
    let a_buf = gpu.upload(&a)?;
    let b_buf = gpu.upload(&b)?;
    let c_buf = gpu.matmul_buf(&a_buf, &b_buf, 2, 2, 2)?;
    let sm_buf = gpu.softmax_buf(&c_buf, 2, 2)?;
    let out = sm_buf.to_vec()?;
    println!("{out:?}");
    Ok(())
}
```

---

## Hardware & OS Feature Matrix

| Platform / OS | Primary `wgpu` Backend(s) | Tested on This Repo | Supported Dtype (`zenuro-gpu`) | Notes |
| --- | --- | --- | --- | --- |
| Windows 10/11 (NVIDIA RTX 4060 Laptop GPU) | Vulkan (`gpu:0`), DirectX 12 (`gpu:1`), OpenGL (`gpu:2`) | Yes (`gpu_ops_match_cpu_reference`, `gpu_bench`) | `f32` | Universal WGSL `f32` support; no CUDA Toolkit required |
| Linux (Vulkan ICD: NVIDIA / AMD RADV / Intel ANV) | Vulkan | Target via `wgpu` | `f32` | Requires functional Vulkan driver (`vulkan-icd`) |
| macOS (Apple Silicon / Intel) | Metal | Target via `wgpu` | `f32` | Uses native Metal compute pipelines through `wgpu` |
| Headless / CPU-only CI (no GPU adapter) | `CpuBackend` (`wgpu` CPU adapters filtered out) | Yes (`CpuBackend` parity reference) | `f32` (`zenuro-tensor` uses `f64`/`f32`) | `WgpuBackend::new(0)` returns `Error::DeviceUnavailable`; callers fall back to `CpuBackend` |

---

## Running Parity Tests & Benchmarks

```bash
cargo test --manifest-path Zenuro/Cargo.toml -p zenuro-gpu -- --nocapture
cargo bench --manifest-path Zenuro/Cargo.toml -p zenuro-gpu --bench gpu_bench -- --warm-up-time 1 --measurement-time 1 --noplot
```
