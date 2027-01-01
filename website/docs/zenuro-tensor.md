# `zenuro-tensor`

**Path:** [`Zenuro/crates/zenuro-tensor`](../Zenuro/crates/zenuro-tensor)

`zenuro-tensor` implements Zenuro's N-dimensional `Tensor` type, row-major shape/stride utilities, NumPy/PyTorch-style broadcasting, indexing and slicing, elementwise math and comparison ops, axis reductions, batched matrix multiplication, concatenation/stacking, pretty formatting, and `wgpu`-backed hardware device discovery.

## Dependencies

- `zenuro-core` — errors, `DType`, `Device`, `Result`.
- `zenuro-math` — 1D dot products, 2D matrix transpose, and 2D matrix multiplication kernels.
- `zenuro-gpu` — `WgpuBackend` + `GpuBuffer` for GPU-resident execution and lazy readback.
- `wgpu` — probes available hardware GPU adapters.
- `rand`, `rand_distr` — uniform and standard normal random initialization with optional deterministic seeding.

---

## Modules & Exports

- `concat` -> `cat`, `stack`
- `device_discovery` -> `available_devices`, `DeviceInfo`
- `display` -> `std::fmt::Display` implementation for `Tensor`
- `index` -> `Slice`
- `ops` -> arithmetic, broadcasting, scalar ops, unary math, comparisons, reductions, `matmul`/`bmm`, and `std::ops` (`+`, `-`, `*`, `/`, unary `-`) on `&Tensor`
- `shape` -> `numel`, `compute_strides`, `is_c_contiguous`, `validate_axis`, `normalize_axis`, `broadcast_shape`, `broadcast_shapes`, `broadcast_strides`, `linear_to_indices`, `indices_to_linear`, `BroadcastStepper`
- `tensor` -> `Tensor`

Top-level re-exports:

```rust
use zenuro_tensor::{available_devices, cat, stack, DeviceInfo, Slice, Tensor};
```

---

## Device Discovery & Selection

Tensors store a resolved `Device` (`Device::Cpu` or `Device::Gpu(index)`).

- `available_devices() -> &'static [DeviceInfo]` probes `Cpu` plus all non-CPU adapters reported by `wgpu`.
- `Tensor` constructors default to `Device::Auto`:
  1. Checks `ZENURO_DEVICE` (`auto`, `cpu`, `gpu:N`, `gpuN`).
  2. Resolves `Auto` to `Device::Cpu` unless `ZENURO_DEVICE=gpu:N` is explicitly set (avoiding silent `f32` precision drift during CPU `f64` autograd).
- Use `.on(Device::gpu(0))` or `.to_device(Device::gpu(0))` to allocate real VRAM `GpuBuffer` storage on `WgpuBackend`. `Tensor::is_gpu_resident()` and `Tensor::gpu_buffer()` expose GPU residency; `add`/`sub`/`mul`/`div` (equal shape), 2D `matmul`, `sum_all`, and `max_all` execute via WGSL shaders on `WgpuBackend` and keep outputs GPU-resident until `as_slice()` lazy readback. Requesting a missing GPU index returns `Error::DeviceUnavailable`.
- Binary operations, `cat`, `stack`, and `matmul` enforce matching devices and return `Error::DeviceMismatch` if operands live on different devices.

---

## API Reference

### Constructors

| Method | Description |
| --- | --- |
| `Tensor::zeros(shape)` / `zeros_like(&other)` | Tensor filled with `0.0`. |
| `Tensor::ones(shape)` / `ones_like(&other)` | Tensor filled with `1.0`. |
| `Tensor::full(shape, val)` / `full_like(&other, val)` | Tensor filled with `val`. |
| `Tensor::scalar(val)` | 0-dimensional scalar tensor (`shape = []`). |
| `Tensor::from_vec(data, shape)` | Creates tensor from `Vec<f64>`, validating `data.len() == numel(shape)`. |
| `Tensor::from_slice(data, shape)` | Creates tensor from `&[f64]`. |
| `Tensor::arange(start, end, step)` | 1D tensor over half-open `[start, end)`. Errors on `step == 0.0`. |
| `Tensor::linspace(start, end, steps)` | 1D tensor of `steps` evenly spaced points over `[start, end]`. |
| `Tensor::eye(n)` | 2D `n x n` identity matrix. |
| `Tensor::rand(shape, seed)` | Uniform `[0.0, 1.0)` samples; deterministic when `seed` is `Some(u64)`. |
| `Tensor::randn(shape, seed)` | Standard normal $N(0, 1)$ samples; deterministic when `seed` is `Some(u64)`. |

### Metadata & Storage Access

- `shape(&self) -> &[usize]`, `strides(&self) -> &[usize]`, `ndim(&self) -> usize`, `numel(&self) -> usize`, `is_empty(&self) -> bool`, `is_contiguous(&self) -> bool`
- `dtype(&self) -> DType`, `device(&self) -> Device`, `on(self, device) -> Result<Self>`, `to_device(&self, device) -> Result<Self>`, `to_dtype(&self, dtype) -> Result<Self>`
- `as_slice(&self) -> &[f64]`, `as_slice_mut(&mut self) -> &mut [f64]`, `to_vec(&self) -> Vec<f64>`, `item(&self) -> Result<f64>`

### Shape Transformations

- `reshape(&self, new_shape: &[usize]) -> Result<Self>`
- `flatten(&self) -> Result<Self>`
- `squeeze(&self, axis: Option<usize>) -> Result<Self>`
- `unsqueeze(&self, axis: usize) -> Result<Self>`
- `t(&self) -> Result<Self>` — 2D transpose.
- `transpose(&self, dim0: usize, dim1: usize) -> Result<Self>` — swaps any two axes on an N-D tensor.
- `permute(&self, dims: &[usize]) -> Result<Self>` — reorders all axes.
- `broadcast_to(&self, target_shape: &[usize]) -> Result<Self>`
- `contiguous(&self) -> Self`

### Indexing & Slicing

- `get(&self, indices: &[usize]) -> Result<f64>`
- `set(&mut self, indices: &[usize], val: f64) -> Result<()>`
- `slice(&self, axis: usize, start: usize, end: usize, step: usize) -> Result<Self>`
- `slice_range<R: RangeBounds<usize>>(&self, axis: usize, range: R) -> Result<Self>`
- `select(&self, axis: usize, index: usize) -> Result<Self>` — extracts a single slice along `axis` and squeezes that axis.
- `index_select(&self, axis: usize, indices: &[usize]) -> Result<Self>` — gathers slices along `axis`.

### Elementwise, Scalar, Unary & Comparison Ops

All binary tensor operations support NumPy/PyTorch-style broadcasting:

- **Binary (broadcasting):** `add`, `sub`, `mul`, `div`, `pow`, `maximum`, `minimum`
- **Operator overloading on `&Tensor`:** `&a + &b`, `&a + b`, `&a - &b`, `&a * &b`, `&a / &b`, `-&a` (all return `Result<Tensor>`, except `-&a` which returns `Tensor`)
- **Scalar:** `add_scalar`, `sub_scalar`, `mul_scalar`, `div_scalar` (errors on `0.0`), `pow_scalar`
- **Unary:** `neg`, `abs`, `exp`, `log` (errors on `<= 0.0`), `sqrt` (errors on `< 0.0`), `sin`, `cos`, `tanh`, `clamp(min, max)`
- **Comparisons (broadcasting, `DType::Bool` metadata, `1.0`/`0.0` values):** `eq_tensor`, `ne_tensor`, `gt_tensor`, `ge_tensor`, `lt_tensor`, `le_tensor`

### Reductions

- **Full-tensor:** `sum_all(&self) -> f64`, `mean_all(&self) -> Result<f64>`, `max_all(&self) -> Result<f64>`, `min_all(&self) -> Result<f64>`, `argmax_all(&self) -> Result<usize>`, `argmin_all(&self) -> Result<usize>`
- **Axis reductions:** `sum(axis, keepdims)`, `mean(axis, keepdims)`, `max(axis, keepdims)`, `min(axis, keepdims)`, `argmax(axis, keepdims)`, `argmin(axis, keepdims)`

### Matrix Multiplication & Combining Tensors

- `dot(&self, other: &Self) -> Result<f64>` — 1D inner product.
- `matmul(&self, other: &Self) -> Result<Self>` — supports:
  - `1D @ 1D` -> `0D` scalar
  - `1D @ 2D` -> `1D`
  - `2D @ 1D` -> `1D`
  - `2D @ 2D` -> `2D`
  - `ND @ ND` -> batched matmul with batch-dimension broadcasting
- `bmm(&self, other: &Self) -> Result<Self>` — strict 3D batched matmul `(B, M, K) @ (B, K, N) -> (B, M, N)`.
- `cat(tensors: &[&Tensor], axis: usize) -> Result<Tensor>` (also `Tensor::cat`)
- `stack(tensors: &[&Tensor], axis: usize) -> Result<Tensor>` (also `Tensor::stack`)

---

## Usage Examples

### Broadcasting, Slicing, and Reductions

```rust
use zenuro_core::{Device, Result};
use zenuro_tensor::{stack, Tensor};

fn main() -> Result<()> {
    let a = Tensor::arange(1.0, 7.0, 1.0)?.reshape(&[2, 3])?.on(Device::Cpu)?;
    let bias = Tensor::from_slice(&[10.0, 20.0, 30.0], &[3])?.on(Device::Cpu)?;

    // Broadcast [2, 3] + [3] -> [2, 3]
    let res = (&a + &bias)?;
    println!("res:\n{res}");

    // Slice columns 1..3 -> [2, 2]
    let sub = res.slice_range(1, 1..3)?;
    assert_eq!(sub.shape(), &[2, 2]);

    // Axis mean with keepdims
    let row_means = res.mean(1, true)?;
    assert_eq!(row_means.shape(), &[2, 1]);

    // Stack two tensors along a new axis 0 -> [2, 2, 3]
    let stacked = stack(&[&a, &res], 0)?;
    assert_eq!(stacked.shape(), &[2, 2, 3]);
    Ok(())
}
```
