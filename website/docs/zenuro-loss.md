# `zenuro-loss`

**Path:** [`Zenuro/crates/zenuro-loss`](../Zenuro/crates/zenuro-loss)

`zenuro-loss` provides differentiable loss functions operating on `zenuro_autograd::Var`.

## Dependencies

- `zenuro-core`, `zenuro-tensor`, `zenuro-autograd`

---

## API Reference

| Function | Signature | Description |
| --- | --- | --- |
| `mse_loss` | `(pred: &Var, target: &Var) -> Result<Var>` | Mean squared error $\frac{1}{N}\sum (p_i - y_i)^2$. |
| `mae_loss` | `(pred: &Var, target: &Var) -> Result<Var>` | Mean absolute error $\frac{1}{N}\sum \|p_i - y_i\|$. |
| `bce_loss` | `(pred: &Var, target: &Var) -> Result<Var>` | Binary cross-entropy for probability predictions in $(0, 1)$. |
| `bce_with_logits_loss` | `(logits: &Var, target: &Var) -> Result<Var>` | Numerically stable binary cross-entropy from raw logits. |
| `cross_entropy_loss` | `(logits: &Var, targets: &[usize]) -> Result<Var>` | Numerically stable categorical cross-entropy over `[batch, classes]` logits and class indices. |
| `huber_loss` | `(pred: &Var, target: &Var, delta: f64) -> Result<Var>` | Smooth L1 / Huber loss with threshold `delta > 0`. |

---

## Usage Example

```rust
use zenuro_autograd::Var;
use zenuro_core::{Device, Result};
use zenuro_loss::cross_entropy_loss;
use zenuro_tensor::Tensor;

fn main() -> Result<()> {
    let logits = Var::new(
        Tensor::from_slice(&[1.0, 2.5, 0.2, -0.5, 0.3, 1.8], &[2, 3])?.on(Device::Cpu)?,
        true,
    );
    let loss = cross_entropy_loss(&logits, &[1, 2])?;
    loss.backward()?;
    Ok(())
}
```
