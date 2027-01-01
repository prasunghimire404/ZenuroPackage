<p align="center">
  <img src="assets/zenuro-logo.svg" width="112" alt="Zenuro logo">
</p>

<h1 align="center">
  <img src="assets/zenuro-wordmark.svg" width="220" alt="Zenuro">
</h1>

<p align="center">
  A modular, Rust-first machine learning framework.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Rust-1.98.1%2B-orange?logo=rust&logoColor=white" alt="Rust 1.98.1 or newer">
  <img src="https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-9296FF" alt="MIT or Apache 2.0">
</p>

Zenuro brings tensor math, automatic differentiation, model training, data tools, classical machine learning, transformers, and inference into a native Rust workspace.

## Features

|                                                                             | Area                      | What you get                                                                                          |
| :-------------------------------------------------------------------------: | ------------------------- | ----------------------------------------------------------------------------------------------------- |
|  <img src="assets/icons/brain-circuit.svg" width="20" height="20" alt="">   | **Neural networks**       | Tensors, reverse-mode autograd, layers, losses, optimizers, and training loops.                       |
| <img src="assets/icons/file-spreadsheet.svg" width="20" height="20" alt=""> | **Data and classical ML** | CSV and Parquet data, preprocessing, statistics, metrics, regression, trees, forests, and clustering. |
|     <img src="assets/icons/database.svg" width="20" height="20" alt="">     | **Language and vision**   | Tokenizers, transformer blocks, language-model utilities, image loading, and vision layers.           |
|     <img src="assets/icons/monitor.svg" width="20" height="20" alt="">      | **Model lifecycle**       | Checkpoints, ONNX inference, quantization, experiment tracking, registries, and serving.              |
|   <img src="assets/icons/chart-column.svg" width="20" height="20" alt="">   | **Numerics and plots**    | CPU operations, optional `wgpu` compute, metrics, and SVG charts.                                     |
|     <img src="assets/icons/package.svg" width="20" height="20" alt="">      | **Composable crates**     | Use the `zenuro` umbrella crate or choose focused crates for a smaller dependency graph.              |

## Quick start

Zenuro requires Rust **1.98.1** or newer. Until the first release is available on crates.io, add the umbrella crate from Git:

```toml
[dependencies]
zenuro = { git = "https://github.com/prasunghimire404/ZenuroPackage", branch = "main" }
```

Train the included XOR example from the workspace root:

```sh
cargo run -p zenuro --example xor
```

For explicit imports instead of the prelude:

```sh
cargo run -p zenuro --example xor_explicit
```

The example trains a small network and prints its loss and predictions:

```rust
use zenuro::prelude::*;

fn main() -> Result<()> {
    let x = tensor(&[0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0], &[4, 2])?;
    let y = tensor(&[0.0, 1.0, 1.0, 0.0], &[4, 1])?;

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

## Crates

| Focus | Packages |
|---|---|
| Foundations | [`zenuro-core`](crates/zenuro-core), [`zenuro-math`](crates/zenuro-math), [`zenuro-tensor`](crates/zenuro-tensor), [`zenuro-gpu`](crates/zenuro-gpu) |
| Differentiable ML | [`zenuro-autograd`](crates/zenuro-autograd), [`zenuro-loss`](crates/zenuro-loss), [`zenuro-nn`](crates/zenuro-nn), [`zenuro-optim`](crates/zenuro-optim), [`zenuro-train`](crates/zenuro-train) |
| Data and classical ML | [`zenuro-data`](crates/zenuro-data), [`zenuro-preprocess`](crates/zenuro-preprocess), [`zenuro-stats`](crates/zenuro-stats), [`zenuro-metrics`](crates/zenuro-metrics), [`zenuro-classic`](crates/zenuro-classic) |
| Language and vision | [`zenuro-tokenizer`](crates/zenuro-tokenizer), [`zenuro-transformer`](crates/zenuro-transformer), [`zenuro-nlp`](crates/zenuro-nlp), [`zenuro-vision`](crates/zenuro-vision) |
| Model lifecycle | [`zenuro-io`](crates/zenuro-io), [`zenuro-infer`](crates/zenuro-infer), [`zenuro-quant`](crates/zenuro-quant), [`zenuro-dist`](crates/zenuro-dist), [`zenuro-track`](crates/zenuro-track), [`zenuro-registry`](crates/zenuro-registry), [`zenuro-monitor`](crates/zenuro-monitor), [`zenuro-serve`](crates/zenuro-serve) |
| Utilities | [`zenuro-plot`](crates/zenuro-plot), [`zenuro`](crates/zenuro) |

See the [package guide](docs/packages.md) and [API notes](docs/packages/) for details. Crate-focused examples live under each crate’s `examples/` directory and are included with the packages.

## Build from source

Run from the workspace root:

```sh
cargo check --workspace
cargo fmt --all --check
```

Tests and linting:

```sh
cargo test --workspace --all-features
cargo clippy --workspace --all-targets --all-features -- -D warnings
```

GPU paths use `wgpu` and require a compatible adapter. CPU is the default device.

## License

Zenuro is dual-licensed under MIT or Apache-2.0, at your option. See [`LICENSE`](LICENSE) and [`LICENSE-MIT`](LICENSE-MIT).
