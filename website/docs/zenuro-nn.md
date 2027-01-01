# `zenuro-nn`

**Path:** [`Zenuro/crates/zenuro-nn`](../Zenuro/crates/zenuro-nn)

`zenuro-nn` provides neural network layers, activations, weight initializers, and the `Sequential` container built on `zenuro-autograd`.

## Dependencies

- `zenuro-core`, `zenuro-tensor`, `zenuro-autograd`, `rand`

---

## Modules & Exports

- `init` -> `xavier_uniform`, `xavier_normal`, `kaiming_normal`
- `layers` -> `Linear`, `Embedding`, `ReLU`, `Sigmoid`, `Tanh`, `Softmax`, `GELU`, `Dropout`
- `module` -> `Module`
- `sequential` -> `Sequential`
- crate root -> re-exports all items above except `init` helpers

---

## API Reference

### `Module` Trait

```rust
pub trait Module {
    fn forward(&self, x: &Var) -> Result<Var>;
    fn parameters(&self) -> Vec<Var>;
    fn train(&mut self);
    fn eval(&mut self);
    fn is_training(&self) -> bool;
    fn to(&mut self, device: Device) -> Result<()>;
    fn num_parameters(&self) -> usize;
}
```

### Layers & Containers

| Component | Construction | Notes |
| --- | --- | --- |
| `Linear` | `Linear::new(in_f, out_f)` / `with_seed(in_f, out_f, seed)` / `without_bias(...)` | Kaiming-initialized `[out_f, in_f]` weight + zero-initialized bias. |
| `Embedding` | `Embedding::new(vocab_size, dim)` / `with_seed(vocab_size, dim, seed)` | Differentiable lookup table (`forward_ids` or `Module::forward`). |
| `ReLU`, `Sigmoid`, `Tanh`, `GELU` | Unit structs | Differentiable activation layers. |
| `Softmax` | `Softmax::new(axis)` | Softmax along `axis`. |
| `Dropout` | `Dropout::new(p)` / `with_seed(p, seed)` | Inverted dropout in `train()` mode; identity in `eval()` mode. |
| `Sequential` | `Sequential::new().add(layer1).add(layer2)` | Composes layers and propagates `parameters`, `train`, `eval`, and `to`. |

---

## Usage Example

```rust
use zenuro_autograd::Var;
use zenuro_core::{Device, Result};
use zenuro_nn::{Linear, Module, ReLU, Sequential};
use zenuro_tensor::Tensor;

fn main() -> Result<()> {
    let mut model = Sequential::new()
        .add(Linear::with_seed(4, 16, 42)?)
        .add(ReLU)
        .add(Linear::with_seed(16, 2, 43)?);
    model.to(Device::Cpu)?;

    let x = Var::from_tensor(Tensor::ones(&[8, 4]).on(Device::Cpu)?);
    let logits = model.forward(&x)?;
    assert_eq!(logits.shape(), &[8, 2]);
    Ok(())
}
```
