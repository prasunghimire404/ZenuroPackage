# `zenuro-train`

**Path:** [`Zenuro/crates/zenuro-train`](../Zenuro/crates/zenuro-train)

`zenuro-train` provides a high-level, Python-simple training loop (`Trainer`), built-in loss dispatch (`Loss`), mini-batch shuffling, validation evaluation, early stopping, `TrainHistory`, and `predict`.

## Dependencies

- `zenuro-core`, `zenuro-tensor`, `zenuro-autograd`, `zenuro-loss`, `zenuro-optim`, `zenuro-nn`, `rand`

---

## API Reference

### `Loss`

- `Loss::Mse`
- `Loss::Mae`
- `Loss::Bce`
- `Loss::BceWithLogits`
- `Loss::CrossEntropy` (expects 1D or `[N, 1]` integer class labels encoded as `f64`)
- `Loss::Huber(delta)`

### `Trainer`

Construct with a built-in optimizer or pass any `Optimizer`:

- `Trainer::adam(&mut model, lr, loss)`
- `Trainer::adamw(&mut model, lr, loss)`
- `Trainer::sgd(&mut model, lr, loss)`
- `Trainer::with_optimizer(&mut model, optimizer, loss)`

Builder options:
- `.epochs(usize)` (default: `100`)
- `.batch_size(usize)` (default: full batch)
- `.seed(u64)` (default: `42`)
- `.shuffle(bool)` (default: `true`)
- `.scheduler(S: LrScheduler)` — steps per epoch and updates optimizer LR
- `.clip_grad_norm(max_norm)` / `.clip_grad_value(max_value)`
- `.early_stopping(patience, min_delta)` (enables `.restore_best_weights(true)` automatically)
- `.restore_best_weights(bool)`
- `.checkpoint_dir(dir, every_epochs: Option<usize>)` — saves `best/` and periodic bundles via `zenuro-io`
- `.on_epoch(|metrics: &EpochMetrics| ...)` — per-epoch callback
- `.log_every(interval)` — emits structured `tracing::info!` epoch logs

Execution methods:
- `.fit(&x, &y) -> Result<TrainHistory>`
- `.fit_with_val(&x_train, &y_train, &x_val, &y_val) -> Result<TrainHistory>`
- `.evaluate(&x, &y) -> Result<f64>`
- `.predict(&x) -> Result<Tensor>` (also free function `predict(&mut model, &x)`)

### `TrainHistory`

- `train_losses: Vec<f64>`
- `val_losses: Vec<f64>`
- `lrs: Vec<f64>`
- `epochs_run: usize`
- `best_epoch: Option<usize>`
- `stopped_early: bool`

---

## Usage Example

```rust
use zenuro_core::Result;
use zenuro_nn::{Linear, Sequential, Sigmoid, Tanh};
use zenuro_tensor::Tensor;
use zenuro_train::{predict, Loss, Trainer};

fn main() -> Result<()> {
    let x = Tensor::from_slice(&[0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0], &[4, 2])?;
    let y = Tensor::from_slice(&[0.0, 1.0, 1.0, 0.0], &[4, 1])?;

    let mut model = Sequential::new()
        .add(Linear::with_seed(2, 8, 101)?)
        .add(Tanh)
        .add(Linear::with_seed(8, 1, 102)?)
        .add(Sigmoid);

    let history = Trainer::adam(&mut model, 0.05, Loss::Mse)
        .epochs(400)
        .fit(&x, &y)?;

    println!("Final loss: {:.6}", history.train_losses.last().unwrap());
    println!("Predictions:\n{}", predict(&mut model, &x)?);
    Ok(())
}
```
