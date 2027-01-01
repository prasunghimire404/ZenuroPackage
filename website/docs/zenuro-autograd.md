# `zenuro-autograd`

**Path:** [`Zenuro/crates/zenuro-autograd`](../Zenuro/crates/zenuro-autograd)

`zenuro-autograd` provides reverse-mode automatic differentiation over `zenuro_tensor::Tensor` using a dynamic computation graph (`Var`), supporting parameter tracking, gradient accumulation, `no_grad`, `detach`, broadcasting gradient reduction, and finite-difference gradient checking (`gradcheck`).

## Dependencies

- `zenuro-core` — errors, `DType`, `Device`, `Tolerance`, `Result`.
- `zenuro-tensor` — underlying `Tensor` storage and numerical operations.

---

## Modules & Exports

- `var` -> `Var`, `no_grad`, `is_grad_enabled`
- `ops` -> differentiable operations, `reduce_grad_to_shape`, and `std::ops` (`+`, `-`, `*`, `/`, unary `-`) on `&Var`
- `gradcheck` -> `gradcheck`

```rust
use zenuro_autograd::{gradcheck, no_grad, Var};
```

---

## API Reference

### `Var` & Graph Control

| Item | Description |
| --- | --- |
| `Var::new(tensor, requires_grad)` | Creates a leaf `Var` with explicit gradient tracking. |
| `Var::from_tensor(tensor)` | Creates a non-differentiable leaf `Var`. |
| `Var::param(tensor)` | Creates a trainable parameter leaf (`requires_grad = true`, `is_param = true`). |
| `Var::zeros` / `Var::ones` / `Var::randn` | Convenience constructors. |
| `data(&self) -> Tensor` / `set_data(&self, Tensor)` | Reads or updates underlying tensor data. |
| `grad(&self) -> Option<Tensor>` | Returns accumulated gradient tensor, if computed. |
| `zero_grad(&self)` | Clears stored gradient (`grad = None`). |
| `detach(&self) -> Var` | Returns a detached leaf `Var` sharing the tensor value without graph edges. |
| `no_grad(f)` / `is_grad_enabled()` | Executes closure `f` without recording computation graph edges. |
| `backward(&self) -> Result<()>` | Runs topological reverse-mode backpropagation from a scalar `Var`. |
| `backward_with_grad(&self, grad: &Tensor) -> Result<()>` | Runs backpropagation starting from an explicit upstream gradient. |

### Differentiable Operations

- **Binary (with broadcast gradient reduction):** `add`, `sub`, `mul`, `div` (plus `&a + &b`, `&a - &b`, `&a * &b`, `&a / &b`)
- **Scalar & unary:** `neg` (`-&a`), `add_scalar`, `sub_scalar`, `mul_scalar`, `div_scalar`, `pow_scalar`, `exp`, `log`, `sqrt`
- **Activations:** `relu`, `sigmoid`, `tanh`, `softmax(axis)`, `log_softmax(axis)`
- **Linear algebra:** `matmul` (1D, 2D, and batched ND with broadcast gradient reduction)
- **Reductions:** `sum_all`, `mean_all`, `sum(axis, keepdims)`, `mean(axis, keepdims)`
- **Shape & combining:** `reshape`, `transpose`, `t`, `broadcast_to`, `Var::cat`, `Var::stack`

### Gradient Checking

`gradcheck(inputs, f, eps, tol) -> Result<()>` compares analytical backward gradients against central finite differences across every element of each differentiable input.

---

## Usage Example

```rust
use zenuro_autograd::Var;
use zenuro_core::{Device, Result};
use zenuro_tensor::Tensor;

fn main() -> Result<()> {
    let x = Var::new(Tensor::from_slice(&[2.0], &[1])?.on(Device::Cpu)?, true);
    let w = Var::param(Tensor::from_slice(&[-3.0], &[1])?.on(Device::Cpu)?);
    let b = Var::param(Tensor::from_slice(&[1.0], &[1])?.on(Device::Cpu)?);

    let y = (&x.mul(&w)? + &b)?;
    let loss = y.mul(&y)?;
    loss.backward()?;

    println!("dL/dw = {:?}", w.grad().unwrap().item()?); // -20.0
    println!("dL/db = {:?}", b.grad().unwrap().item()?); // -10.0
    Ok(())
}
```
