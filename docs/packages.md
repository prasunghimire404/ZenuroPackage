# Zenuro packages

Zenuro is split into small Rust crates. Add `zenuro` for the common APIs, or add focused crates such as `zenuro-tensor` when you only need one part.

## Install

Add the umbrella package from crates.io:

```sh
cargo add zenuro
```

Add a focused package instead:

```sh
cargo add zenuro-tensor
```

To install the command-line app, clone the source repository and install its binary. The CLI is included in the repository but is not a crates.io package:

```sh
git clone https://github.com/prasunghimire404/ZenuroPackage.git
cd ZenuroPackage
cargo install --path apps/zenuro-cli
zenuro --help
```

## CLI

The CLI supports training, evaluation, prediction, model registration, export, and serving. Use `zenuro --help` to see the available commands and options.

## Packages

### Umbrella

| Crate | Purpose | Install | Guide |
| --- | --- | --- | --- |
| [`zenuro`](https://crates.io/crates/zenuro) | Umbrella crate and prelude for common ML workflows. | `cargo add zenuro` | [API guide](packages/umbrella.md) |

### Core and compute

| Crate | Purpose | Install | Guide |
| --- | --- | --- | --- |
| [`zenuro-core`](https://crates.io/crates/zenuro-core) | Shared errors, devices, dtypes, run configuration, and numeric tolerances. | `cargo add zenuro-core` | [API guide](packages/core.md) |
| [`zenuro-math`](https://crates.io/crates/zenuro-math) | Vector, matrix, and linear algebra primitives. | `cargo add zenuro-math` | [API guide](packages/math.md) |
| [`zenuro-tensor`](https://crates.io/crates/zenuro-tensor) | N-dimensional tensors, operations, reductions, slicing, and device placement. | `cargo add zenuro-tensor` | [API guide](packages/tensor.md) |
| [`zenuro-gpu`](https://crates.io/crates/zenuro-gpu) | CPU reference and `wgpu` compute backends. | `cargo add zenuro-gpu` | [API guide](packages/gpu.md) |
| [`zenuro-autograd`](https://crates.io/crates/zenuro-autograd) | Reverse-mode differentiation and trainable variables. | `cargo add zenuro-autograd` | [API guide](packages/autograd.md) |

### Models and training

| Crate | Purpose | Install | Guide |
| --- | --- | --- | --- |
| [`zenuro-nn`](https://crates.io/crates/zenuro-nn) | Neural network layers, activations, and sequential models. | `cargo add zenuro-nn` | [API guide](packages/nn.md) |
| [`zenuro-loss`](https://crates.io/crates/zenuro-loss) | Differentiable regression and classification losses. | `cargo add zenuro-loss` | [API guide](packages/loss.md) |
| [`zenuro-optim`](https://crates.io/crates/zenuro-optim) | SGD and Adam optimizers, clipping, and learning-rate schedules. | `cargo add zenuro-optim` | [API guide](packages/optim.md) |
| [`zenuro-train`](https://crates.io/crates/zenuro-train) | Mini-batch training, validation, prediction, and early stopping. | `cargo add zenuro-train` | [API guide](packages/train.md) |
| [`zenuro-classic`](https://crates.io/crates/zenuro-classic) | Regression, KNN, trees, forests, Naive Bayes, KMeans, and cross-validation. | `cargo add zenuro-classic` | [API guide](packages/classic.md) |
| [`zenuro-transformer`](https://crates.io/crates/zenuro-transformer) | Transformer blocks, language models, KV cache, and sampling. | `cargo add zenuro-transformer` | [API guide](packages/transformer.md) |
| [`zenuro-vision`](https://crates.io/crates/zenuro-vision) | Image loading, convolutions, pooling, normalization, and flattening. | `cargo add zenuro-vision` | [API guide](packages/vision.md) |

### Data and language

| Crate | Purpose | Install | Guide |
| --- | --- | --- | --- |
| [`zenuro-data`](https://crates.io/crates/zenuro-data) | Data readers, dataframes, datasets, loaders, and splits. | `cargo add zenuro-data` | [API guide](packages/data.md) |
| [`zenuro-preprocess`](https://crates.io/crates/zenuro-preprocess) | Imputation, scaling, encoding, and serializable pipelines. | `cargo add zenuro-preprocess` | [API guide](packages/preprocess.md) |
| [`zenuro-stats`](https://crates.io/crates/zenuro-stats) | Descriptive statistics, distributions, correlation, and hypothesis tests. | `cargo add zenuro-stats` | [API guide](packages/stats.md) |
| [`zenuro-tokenizer`](https://crates.io/crates/zenuro-tokenizer) | Character, byte, and BPE tokenization. | `cargo add zenuro-tokenizer` | [API guide](packages/tokenizer.md) |
| [`zenuro-nlp`](https://crates.io/crates/zenuro-nlp) | Padded text batches and language-model generation. | `cargo add zenuro-nlp` | [API guide](packages/nlp.md) |

### Inference and lifecycle

| Crate | Purpose | Install | Guide |
| --- | --- | --- | --- |
| [`zenuro-io`](https://crates.io/crates/zenuro-io) | Validated model checkpoints and bundles. | `cargo add zenuro-io` | [API guide](packages/io.md) |
| [`zenuro-infer`](https://crates.io/crates/zenuro-infer) | No-gradient prediction and supported ONNX execution. | `cargo add zenuro-infer` | [API guide](packages/infer.md) |
| [`zenuro-quant`](https://crates.io/crates/zenuro-quant) | Int8/int4 quantization and quantized linear layers. | `cargo add zenuro-quant` | [API guide](packages/quant.md) |
| [`zenuro-dist`](https://crates.io/crates/zenuro-dist) | Multi-worker training and weighted gradient averaging. | `cargo add zenuro-dist` | [API guide](packages/dist.md) |
| [`zenuro-track`](https://crates.io/crates/zenuro-track) | Experiment records, metrics, and artifacts. | `cargo add zenuro-track` | [API guide](packages/track.md) |
| [`zenuro-registry`](https://crates.io/crates/zenuro-registry) | Versioned model records, integrity checks, lineage, and promotion. | `cargo add zenuro-registry` | [API guide](packages/registry.md) |
| [`zenuro-monitor`](https://crates.io/crates/zenuro-monitor) | Request metrics, Prometheus exposition, and feature-drift checks. | `cargo add zenuro-monitor` | [API guide](packages/monitor.md) |
| [`zenuro-serve`](https://crates.io/crates/zenuro-serve) | Axum/Tokio prediction server with batching, auth, metrics, and shutdown. | `cargo add zenuro-serve` | [API guide](packages/serve.md) |

### Utilities

| Crate | Purpose | Install | Guide |
| --- | --- | --- | --- |
| [`zenuro-metrics`](https://crates.io/crates/zenuro-metrics) | Classification and regression evaluation metrics. | `cargo add zenuro-metrics` | [API guide](packages/metrics.md) |
| [`zenuro-plot`](https://crates.io/crates/zenuro-plot) | SVG loss, metric, bar, ROC, and confusion-matrix charts. | `cargo add zenuro-plot` | [API guide](packages/plot.md) |

## Run an example

Run examples from the cloned workspace root:

```sh
cargo run -p zenuro --example xor
```

See the [workspace README](../README.md) for a complete quick start.
