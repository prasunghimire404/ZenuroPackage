# Zenuro packages

Zenuro is a modular Rust machine learning framework. Start with the umbrella crate for the full prelude, or add a focused crate for a smaller dependency set.

## Install

Add the umbrella package from crates.io:

```sh
cargo add zenuro
```

Add a focused package instead:

```sh
cargo add zenuro-tensor
```

To browse or build the workspace source, clone the package repository:

```sh
git clone https://github.com/prasunghimire404/ZenuroPackage.git
cd ZenuroPackage
```

## Packages

### Umbrella

| Crate | Purpose | Guide |
| --- | --- | --- |
| [`zenuro`](https://crates.io/crates/zenuro) | Umbrella crate and prelude for common ML workflows. | [API guide](packages/umbrella.md) |

### Core and compute

| Crate | Purpose | Guide |
| --- | --- | --- |
| [`zenuro-core`](https://crates.io/crates/zenuro-core) | Shared errors, devices, dtypes, run configuration, and numeric tolerances. | [API guide](packages/core.md) |
| [`zenuro-math`](https://crates.io/crates/zenuro-math) | Vector, matrix, and linear algebra primitives. | [API guide](packages/math.md) |
| [`zenuro-tensor`](https://crates.io/crates/zenuro-tensor) | N-dimensional tensors, operations, reductions, slicing, and device placement. | [API guide](packages/tensor.md) |
| [`zenuro-gpu`](https://crates.io/crates/zenuro-gpu) | CPU reference and `wgpu` compute backends. | [API guide](packages/gpu.md) |
| [`zenuro-autograd`](https://crates.io/crates/zenuro-autograd) | Reverse-mode differentiation and trainable variables. | [API guide](packages/autograd.md) |

### Models and training

| Crate | Purpose | Guide |
| --- | --- | --- |
| [`zenuro-nn`](https://crates.io/crates/zenuro-nn) | Neural network layers, activations, and sequential models. | [API guide](packages/nn.md) |
| [`zenuro-loss`](https://crates.io/crates/zenuro-loss) | Differentiable regression and classification losses. | [API guide](packages/loss.md) |
| [`zenuro-optim`](https://crates.io/crates/zenuro-optim) | SGD and Adam optimizers, clipping, and learning-rate schedules. | [API guide](packages/optim.md) |
| [`zenuro-train`](https://crates.io/crates/zenuro-train) | Mini-batch training, validation, prediction, and early stopping. | [API guide](packages/train.md) |
| [`zenuro-classic`](https://crates.io/crates/zenuro-classic) | Regression, KNN, trees, forests, Naive Bayes, KMeans, and cross-validation. | [API guide](packages/classic.md) |
| [`zenuro-transformer`](https://crates.io/crates/zenuro-transformer) | Transformer blocks, language models, KV cache, and sampling. | [API guide](packages/transformer.md) |
| [`zenuro-vision`](https://crates.io/crates/zenuro-vision) | Image loading, convolutions, pooling, normalization, and flattening. | [API guide](packages/vision.md) |

### Data and language

| Crate | Purpose | Guide |
| --- | --- | --- |
| [`zenuro-data`](https://crates.io/crates/zenuro-data) | Data readers, dataframes, datasets, loaders, and splits. | [API guide](packages/data.md) |
| [`zenuro-preprocess`](https://crates.io/crates/zenuro-preprocess) | Imputation, scaling, encoding, and serializable pipelines. | [API guide](packages/preprocess.md) |
| [`zenuro-stats`](https://crates.io/crates/zenuro-stats) | Descriptive statistics, distributions, correlation, and hypothesis tests. | [API guide](packages/stats.md) |
| [`zenuro-tokenizer`](https://crates.io/crates/zenuro-tokenizer) | Character, byte, and BPE tokenization. | [API guide](packages/tokenizer.md) |
| [`zenuro-nlp`](https://crates.io/crates/zenuro-nlp) | Padded text batches and language-model generation. | [API guide](packages/nlp.md) |

### Inference and lifecycle

| Crate | Purpose | Guide |
| --- | --- | --- |
| [`zenuro-io`](https://crates.io/crates/zenuro-io) | Validated model checkpoints and bundles. | [API guide](packages/io.md) |
| [`zenuro-infer`](https://crates.io/crates/zenuro-infer) | No-gradient prediction and supported ONNX execution. | [API guide](packages/infer.md) |
| [`zenuro-quant`](https://crates.io/crates/zenuro-quant) | Int8/int4 quantization and quantized linear layers. | [API guide](packages/quant.md) |
| [`zenuro-dist`](https://crates.io/crates/zenuro-dist) | Multi-worker training and weighted gradient averaging. | [API guide](packages/dist.md) |
| [`zenuro-track`](https://crates.io/crates/zenuro-track) | Experiment records, metrics, and artifacts. | [API guide](packages/track.md) |
| [`zenuro-registry`](https://crates.io/crates/zenuro-registry) | Versioned model records, integrity checks, lineage, and promotion. | [API guide](packages/registry.md) |
| [`zenuro-monitor`](https://crates.io/crates/zenuro-monitor) | Request metrics, Prometheus exposition, and feature-drift checks. | [API guide](packages/monitor.md) |
| [`zenuro-serve`](https://crates.io/crates/zenuro-serve) | Axum/Tokio prediction server with batching, auth, metrics, and shutdown. | [API guide](packages/serve.md) |

### Utilities

| Crate | Purpose | Guide |
| --- | --- | --- |
| [`zenuro-metrics`](https://crates.io/crates/zenuro-metrics) | Classification and regression evaluation metrics. | [API guide](packages/metrics.md) |
| [`zenuro-plot`](https://crates.io/crates/zenuro-plot) | SVG loss, metric, bar, ROC, and confusion-matrix charts. | [API guide](packages/plot.md) |

## Run an example

Run examples from the cloned workspace root:

```sh
cargo run -p zenuro --example xor
```

See the [workspace README](../README.md) for a complete quick start.
