# Zenuro package guide

Zenuro is a Cargo workspace of focused crates. Use the umbrella package `zenuro` for a convenient prelude, or depend on individual crates to choose the APIs and dependency graph your application needs. Each package page describes its purpose, main public APIs, and important constructor or operation parameters. Runnable examples are in each crate's `examples/` directory.

Run a package example from the repository root with:

```sh
cargo run -p <package-name> --example <example-name>
```

## Package guide

| Package | Use case | Details and parameters |
| --- | --- | --- |
| [`zenuro`](packages/umbrella.md) | One-import access to the framework; use Cargo features to select breadth. | [Umbrella API and feature flags](packages/umbrella.md) |
| [`zenuro-core`](packages/core.md) | Shared errors, devices, dtypes, run configuration, and numeric tolerances. | [`RunConfig`, `Device`, `DType`, `Tolerance`](packages/core.md) |
| [`zenuro-math`](packages/math.md) | Vectors, matrices, and low-level linear algebra. | Dimensions, solver, and tolerance examples (packages/math.md). |
| [`zenuro-tensor`](packages/tensor.md) | N-dimensional tensors, operations, reductions, slicing, and device placement. | Shapes, axes, slicing, and devices (packages/tensor.md). |
| [`zenuro-gpu`](packages/gpu.md) | CPU reference and `wgpu` compute backends and GPU buffers. | Backend operations and dimensions (packages/gpu.md). |
| [`zenuro-autograd`](packages/autograd.md) | Reverse-mode differentiation and trainable variables. | Gradient tracking, backward passes, and `no_grad` (packages/autograd.md). |
| [`zenuro-loss`](packages/loss.md) | Differentiable regression and classification losses. | Prediction/target shapes, class indices, and Huber `delta` (packages/loss.md). |
| [`zenuro-nn`](packages/nn.md) | Layers, activations, modules, and sequential models. | Feature widths, initialization seeds, and module behavior (packages/nn.md). |
| [`zenuro-optim`](packages/optim.md) | SGD/Adam-family optimizers, clipping, and learning-rate schedules. | Learning rates, betas, weight decay, and clipping thresholds (packages/optim.md). |
| [`zenuro-train`](packages/train.md) | Mini-batch training loops, validation, prediction, and early stopping. | Epochs, batch size, loss, seed, and stopping controls (packages/train.md). |
| [`zenuro-data`](packages/data.md) | Safe multi-format readers, dataframes, datasets, loaders, and splits. | Reader limits, columns, batch size, and split ratios (packages/data.md). |
| [`zenuro-preprocess`](packages/preprocess.md) | Imputation, scaling, encoding, and serializable pipelines. | Imputation strategy, feature range, and pipeline steps (packages/preprocess.md). |
| [`zenuro-stats`](packages/stats.md) | Descriptive statistics, distributions, correlation, and hypothesis tests. | Sample counts, distribution parameters, and test inputs (packages/stats.md). |
| [`zenuro-metrics`](packages/metrics.md) | Classification and regression evaluation. | Class labels, positive class, class count, and score arrays (packages/metrics.md). |
| [`zenuro-classic`](packages/classic.md) | Linear/logistic regression, KNN, trees, forests, Naive Bayes, KMeans, and CV. | Neighbors, tree depth, regularization, iterations, and seeds (packages/classic.md). |
| [`zenuro-tokenizer`](packages/tokenizer.md) | Character, byte, and BPE tokenization. | Corpus, vocabulary, special tokens, and encode/decode behavior (packages/tokenizer.md). |
| [`zenuro-transformer`](packages/transformer.md) | Transformer blocks, language models, KV cache, and sampling. | Vocabulary, width, heads, layers, context, dropout, and seed (packages/transformer.md). |
| [`zenuro-nlp`](packages/nlp.md) | Padded text batches and language-model generation. | Pad ID, sequence length, token budget, sampling strategy, and seed (packages/nlp.md). |
| [`zenuro-vision`](packages/vision.md) | Image loading, convolutions, pooling, normalization, and flattening. | Channels, kernel size, stride, padding, and resize (packages/vision.md). |
| [`zenuro-io`](packages/io.md) | Validated model checkpoints and bundles. | Metadata, architecture, seed, device, and bundle path (packages/io.md). |
| [`zenuro-infer`](packages/infer.md) | No-grad prediction and supported ONNX execution. | Model, checkpoint, input tensor, and batch size (packages/infer.md). |
| [`zenuro-quant`](packages/quant.md) | Int8/int4 quantization and quantized linear layers. | Tensor, channel axis, and quantization error metrics (packages/quant.md). |
| [`zenuro-dist`](packages/dist.md) | Single-process multi-worker training and weighted gradient averaging. | Worker gradients, weights, replicas, and worker devices (packages/dist.md). |
| [`zenuro-track`](packages/track.md) | Local experiment records, metrics, and artifacts. | Run name, seed, config, metric step, and artifact filename (packages/track.md). |
| [`zenuro-registry`](packages/registry.md) | Versioned model records, integrity checks, lineage, and promotion. | Model name, checkpoint path, lineage, metadata, and stage (packages/registry.md). |
| [`zenuro-monitor`](packages/monitor.md) | Request metrics, Prometheus exposition, and feature-drift checks. | Latency, error flag, baseline samples, and drift threshold (packages/monitor.md). |
| [`zenuro-serve`](packages/serve.md) | Axum/Tokio prediction server with batching, auth, metrics, and shutdown. | Address, batch limits, timeout, body size, and API key (packages/serve.md). |
| [`zenuro-plot`](packages/plot.md) | SVG loss, metric, bar, ROC, and confusion-matrix charts. | Output path, title, dimensions, labels, and series data (packages/plot.md). |
