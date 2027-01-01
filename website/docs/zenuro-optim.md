# `zenuro-optim`

**Path:** [`Zenuro/crates/zenuro-optim`](../Zenuro/crates/zenuro-optim)

`zenuro-optim` implements gradient-based optimizers, gradient clipping utilities, and learning-rate schedulers for `zenuro_autograd::Var` parameters.

## Dependencies

- `zenuro-core`, `zenuro-tensor`, `zenuro-autograd`

---

## API Reference

### `Optimizer` Trait

```rust
pub trait Optimizer {
    fn step(&mut self) -> Result<()>;
    fn zero_grad(&self);
    fn lr(&self) -> f64;
    fn set_lr(&mut self, lr: f64);
}
```

### Optimizers

| Type | Builders | Description |
| --- | --- | --- |
| `SGD` | `SGD::new(params, lr).momentum(m).weight_decay(wd)` | Stochastic gradient descent with optional momentum and L2 weight decay. |
| `Adam` | `Adam::new(params, lr).betas(b1, b2).eps(e).weight_decay(wd)` | Adaptive moment estimation with bias correction and coupled L2 penalty. |
| `AdamW` | `AdamW::new(params, lr).betas(b1, b2).eps(e).weight_decay(wd)` | Adam with decoupled weight decay. |

### Gradient Clipping

- `clip_grad_norm(params: &[Var], max_norm: f64) -> Result<f64>` — rescales parameter gradients when the global L2 norm exceeds `max_norm`; returns the pre-clipping norm.
- `clip_grad_value(params: &[Var], max_value: f64) -> Result<()>` — clamps gradient elements to `[-max_value, max_value]`.

### Learning-Rate Schedulers (`LrScheduler`)

- `StepLR::new(base_lr, step_size, gamma)` — decays `lr` by `gamma` every `step_size` calls to `step(&mut opt)`.
- `CosineAnnealingLR::new(base_lr, t_max, min_lr)` — cosine annealing from `base_lr` down to `min_lr`.
- `WarmupLR::new(start_lr, target_lr, warmup_steps)` — linear warmup from `start_lr` to `target_lr`.

---

## Usage Example

```rust
use zenuro_autograd::Var;
use zenuro_core::{Device, Result};
use zenuro_optim::{clip_grad_norm, AdamW, LrScheduler, Optimizer, StepLR};
use zenuro_tensor::Tensor;

fn main() -> Result<()> {
    let w = Var::param(Tensor::ones(&[2, 2]).on(Device::Cpu)?);
    let mut opt = AdamW::new(vec![w.clone()], 0.01).weight_decay(1e-2);
    let mut sched = StepLR::new(0.01, 10, 0.5);

    opt.zero_grad();
    let loss = w.mul(&w)?.sum_all();
    loss.backward()?;
    clip_grad_norm(&[w], 1.0)?;
    opt.step()?;
    sched.step(&mut opt);
    Ok(())
}
```
