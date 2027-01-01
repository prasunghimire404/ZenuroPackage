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

Use Zenuro to work with tensors, compute gradients, train neural networks, read data, build classical models, and run transformer or ONNX inference in Rust.

## Features

|                                                                             | Area                      | What you get                                                                                          |
| :-------------------------------------------------------------------------: | ------------------------- | ----------------------------------------------------------------------------------------------------- |
|  <img src="assets/icons/brain-circuit.svg" width="20" height="20" alt="">   | **Neural networks**       | Tensors, reverse-mode autograd, layers, losses, optimizers, and training loops.                       |
| <img src="assets/icons/file-spreadsheet.svg" width="20" height="20" alt=""> | **Data and classical ML** | CSV and Parquet data, preprocessing, statistics, metrics, regression, trees, forests, and clustering. |
|     <img src="assets/icons/database.svg" width="20" height="20" alt="">     | **Language and vision**   | Tokenizers, transformer blocks, language-model utilities, image loading, and vision layers.           |
|     <img src="assets/icons/monitor.svg" width="20" height="20" alt="">      | **Model lifecycle**       | Checkpoints, ONNX inference, quantization, experiment tracking, registries, and serving.              |
|   <img src="assets/icons/chart-column.svg" width="20" height="20" alt="">   | **Numerics and plots**    | CPU operations, optional `wgpu` compute, metrics, and SVG charts.                                     |
|     <img src="assets/icons/package.svg" width="20" height="20" alt="">      | **Composable crates**     | Use the `zenuro` umbrella crate or choose focused crates for a smaller dependency graph.              |

## Install

Zenuro requires Rust **1.98.1** or newer. Add the umbrella crate from crates.io:

```sh
cargo add zenuro
```

For a smaller dependency set, add only the crates your project needs. The [package guide](docs/packages.md) lists every crate and its install command. For example:

```sh
cargo add zenuro-tensor
```

### Install the CLI

The CLI is included in the source repository and is not a crates.io package. Clone the repository and install its binary:

```sh
git clone https://github.com/prasunghimire404/ZenuroPackage.git
cd ZenuroPackage
cargo install --path apps/zenuro-cli
zenuro --help
```

## Quick start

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

| Group | Crate | Install | What it does |
|---|---|---|---|
| Umbrella | [`zenuro`](crates/zenuro) | `cargo add zenuro` | Common APIs and prelude. |
| Core | [`zenuro-core`](crates/zenuro-core) | `cargo add zenuro-core` | Shared errors, data types, devices, and config. |
| Core | [`zenuro-math`](crates/zenuro-math) | `cargo add zenuro-math` | Vector and matrix operations. |
| Core | [`zenuro-tensor`](crates/zenuro-tensor) | `cargo add zenuro-tensor` | N-dimensional tensors and tensor operations. |
| Core | [`zenuro-gpu`](crates/zenuro-gpu) | `cargo add zenuro-gpu` | CPU and GPU compute backends. |
| Core | [`zenuro-autograd`](crates/zenuro-autograd) | `cargo add zenuro-autograd` | Automatic differentiation and gradients. |
| Models | [`zenuro-nn`](crates/zenuro-nn) | `cargo add zenuro-nn` | Neural network layers and models. |
| Models | [`zenuro-loss`](crates/zenuro-loss) | `cargo add zenuro-loss` | Regression and classification losses. |
| Models | [`zenuro-optim`](crates/zenuro-optim) | `cargo add zenuro-optim` | Optimizers, gradient clipping, and schedules. |
| Models | [`zenuro-train`](crates/zenuro-train) | `cargo add zenuro-train` | Model training, validation, and prediction. |
| Models | [`zenuro-classic`](crates/zenuro-classic) | `cargo add zenuro-classic` | Regression, trees, forests, clustering, and more. |
| Models | [`zenuro-transformer`](crates/zenuro-transformer) | `cargo add zenuro-transformer` | Transformer blocks and language models. |
| Models | [`zenuro-vision`](crates/zenuro-vision) | `cargo add zenuro-vision` | Image loading and vision layers. |
| Data | [`zenuro-data`](crates/zenuro-data) | `cargo add zenuro-data` | Data readers, dataframes, and loaders. |
| Data | [`zenuro-preprocess`](crates/zenuro-preprocess) | `cargo add zenuro-preprocess` | Scaling, encoding, and imputation. |
| Data | [`zenuro-stats`](crates/zenuro-stats) | `cargo add zenuro-stats` | Statistics, distributions, and tests. |
| Data | [`zenuro-tokenizer`](crates/zenuro-tokenizer) | `cargo add zenuro-tokenizer` | Character, byte, and BPE tokenizers. |
| Data | [`zenuro-nlp`](crates/zenuro-nlp) | `cargo add zenuro-nlp` | Text batching and generation. |
| Runtime | [`zenuro-io`](crates/zenuro-io) | `cargo add zenuro-io` | Model checkpoints and bundles. |
| Runtime | [`zenuro-infer`](crates/zenuro-infer) | `cargo add zenuro-infer` | Prediction and ONNX inference. |
| Runtime | [`zenuro-quant`](crates/zenuro-quant) | `cargo add zenuro-quant` | Int8/int4 quantization. |
| Runtime | [`zenuro-dist`](crates/zenuro-dist) | `cargo add zenuro-dist` | Multi-worker training. |
| Runtime | [`zenuro-track`](crates/zenuro-track) | `cargo add zenuro-track` | Experiment configs, metrics, and artifacts. |
| Runtime | [`zenuro-registry`](crates/zenuro-registry) | `cargo add zenuro-registry` | Model versions and promotion stages. |
| Runtime | [`zenuro-monitor`](crates/zenuro-monitor) | `cargo add zenuro-monitor` | Request metrics and drift checks. |
| Runtime | [`zenuro-serve`](crates/zenuro-serve) | `cargo add zenuro-serve` | HTTP prediction server. |
| Utilities | [`zenuro-metrics`](crates/zenuro-metrics) | `cargo add zenuro-metrics` | Classification and regression metrics. |
| Utilities | [`zenuro-plot`](crates/zenuro-plot) | `cargo add zenuro-plot` | SVG charts for models and metrics. |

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
