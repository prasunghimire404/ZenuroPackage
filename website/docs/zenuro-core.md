# `zenuro-core`

**Path:** [`Zenuro/crates/zenuro-core`](../Zenuro/crates/zenuro-core)

`zenuro-core` defines the foundational types shared across all Zenuro crates: unified error handling, data types, compute devices, numerical tolerance policies, and run configuration.

## Dependencies

- `thiserror` — derives `std::error::Error` and formatted display messages for `ZenuroError`.
- `serde` — derives `Serialize` and `Deserialize` for `DType`, `Device`, `Tolerance`, and `RunConfig`.

---

## Modules & Exports

`zenuro-core` exposes four modules and re-exports their primary items at the crate root and in `zenuro_core::prelude`:

- `config` -> `RunConfig`, `Tolerance`
- `device` -> `Device`
- `dtype` -> `DType`
- `error` -> `Error`, `Result`, `ZenuroError`
- `prelude` -> re-exports all of the above

```rust
use zenuro_core::prelude::*;
```

---

## API Reference

### `error::ZenuroError` (`Error`, `Result<T>`)

Unified error enum returned by all Zenuro operations (`pub type Error = ZenuroError;` and `pub type Result<T> = std::result::Result<T, ZenuroError>;`):

| Variant | Fields | Description |
| --- | --- | --- |
| `ShapeMismatch` | `{ expected: Vec<usize>, got: Vec<usize> }` | Tensor or vector dimensions do not match the operation requirements. |
| `BroadcastError` | `{ lhs: Vec<usize>, rhs: Vec<usize> }` | Shapes cannot be broadcast together under NumPy/PyTorch rules. |
| `InvalidAxis` | `{ axis: usize, ndim: usize }` | Requested axis index is out of range for tensor rank `ndim`. |
| `OutOfBounds` | `{ index: usize, len: usize }` | Element index or slice boundary exceeds dimension length `len`. |
| `DTypeMismatch` | `{ expected: DType, got: DType }` | Operands have incompatible data types. |
| `UnsupportedDType` | `(DType)` | Operation does not support the given `DType`. |
| `DeviceMismatch` | `{ expected: Device, got: Device }` | Operands reside on different devices. |
| `DeviceUnavailable` | `{ device: Device, reason: String }` | Requested hardware device is unavailable on this host. |
| `EmptyTensor` | — | Operation requires at least one element (e.g., `mean_all`, `max_all`, `cat(&[], 0)`). |
| `InvalidConfig` | `(String)` | Invalid configuration parameter (e.g., zero step in `arange`). |
| `NumericalError` | `(String)` | Domain error in numerical operation (e.g., division by zero, `log` of `<= 0`, `sqrt` of `< 0`). |

### `device::Device`

Represents a target compute device:

```rust
pub enum Device {
    #[default]
    Auto,
    Cpu,
    Gpu(usize),
}
```

**Methods:**
- `Device::gpu(index: usize) -> Self` — constructs `Device::Gpu(index)`.
- `is_auto(&self) -> bool`
- `is_cpu(&self) -> bool`
- `is_gpu(&self) -> bool`
- `gpu_index(&self) -> Option<usize>`
- Implements `Display`: `"auto"`, `"cpu"`, `"gpu:{idx}"`.

### `dtype::DType`

Represents supported element data types:

```rust
pub enum DType {
    #[default]
    F32,
    F64,
    I64,
    U32,
    Bool,
}
```

**Methods:**
- `size_in_bytes(&self) -> usize` — `F32`/`U32` = 4, `F64`/`I64` = 8, `Bool` = 1.
- `is_float(&self) -> bool` — `true` for `F32` and `F64`.
- `is_int(&self) -> bool` — `true` for `I64` and `U32`.
- Implements `Display`: `"f32"`, `"f64"`, `"i64"`, `"u32"`, `"bool"`.

### `config::Tolerance`

Numerical closeness comparison policy using `|actual - expected| <= atol + rtol * |expected|`:

- `Tolerance::F32_DEFAULT`: `atol: 1e-5`, `rtol: 1e-4`
- `Tolerance::F64_DEFAULT`: `atol: 1e-10`, `rtol: 1e-8`
- `Tolerance::default()`: `Tolerance::F32_DEFAULT`
- `tol.is_close(actual: f64, expected: f64) -> bool` — returns `false` if either value is `NaN`.

### `config::RunConfig`

Reproducibility configuration struct:

- `seed: u64` (default: `42`)
- `device: Device` (default: `Device::Auto`)

---

## Usage Example

```rust
use zenuro_core::prelude::*;

fn check_values() -> Result<()> {
    let cfg = RunConfig::default();
    assert_eq!(cfg.seed, 42);
    assert_eq!(cfg.device, Device::Auto);

    let gpu = Device::gpu(0);
    println!("Target device: {gpu}");

    let tol = Tolerance::F64_DEFAULT;
    if !tol.is_close(0.1 + 0.2, 0.3) {
        return Err(Error::NumericalError("unexpected drift".into()));
    }
    Ok(())
}
```
