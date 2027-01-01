# Zenuro — Rust AI/ML Framework Documentation

Zenuro is a Rust-first, modular AI/ML framework with zero Python runtime dependencies. It provides foundational numerical types, linear algebra primitives, an N-dimensional tensor engine with hardware device discovery (`Cpu` and `wgpu`-detected GPUs), reverse-mode autograd, loss functions, optimizers, neural network layers, and a Python-simple training API.

---

## Architecture & Workspace Crates

Zenuro is organized as a Cargo virtual workspace under [`Zenuro/`](../Zenuro/Cargo.toml) with downward-only dependencies:

```text
zenuro (umbrella package + prelude)
  │
  └──► zenuro-train (Trainer, Loss, TrainHistory, predict)
         │
         ├──► zenuro-nn       (Module, Sequential, Linear, ReLU, Sigmoid, Tanh, Softmax, GELU, Dropout)
         ├──► zenuro-optim    (Optimizer, SGD, Adam, AdamW, clip_grad_norm, StepLR, CosineAnnealingLR, WarmupLR)
         └──► zenuro-loss     (mse_loss, mae_loss, bce_loss, bce_with_logits_loss, cross_entropy_loss, huber_loss)
                │
                └──► zenuro-autograd (Var, backward, no_grad, detach, gradcheck)
                       │
                       └──► zenuro-tensor (Tensor, shape/strides, broadcasting, matmul, device discovery)
                              │
                              ├──► zenuro-math (dot, norm_l1, norm_l2, axpy, transpose, matmul, matvec)
                              └──► zenuro-core (ZenuroError, DType, Device, Tolerance, RunConfig, prelude)
```

### Active Packages

| Crate | Path | Purpose | Documentation |
| --- | --- | --- | --- |
| `zenuro` | [`Zenuro/crates/zenuro`](../Zenuro/crates/zenuro) | Umbrella crate and `prelude` for single-import Python-simple workflows. | [zenuro.md](./zenuro.md) |
| `zenuro-core` | [`Zenuro/crates/zenuro-core`](../Zenuro/crates/zenuro-core) | Unified errors, `DType`, `Device`, numerical tolerance policy, and `RunConfig`. | [zenuro-core.md](./zenuro-core.md) |
| `zenuro-math` | [`Zenuro/crates/zenuro-math`](../Zenuro/crates/zenuro-math) | Low-level row-major vector and matrix numerical primitives (`dot`, `axpy`, `matmul`, `transpose`). | [zenuro-math.md](./zenuro-math.md) |
| `zenuro-tensor` | [`Zenuro/crates/zenuro-tensor`](../Zenuro/crates/zenuro-tensor) | N-dimensional `Tensor` with CPU `Vec<f64>` and GPU-resident `GpuBuffer` backing, broadcasting, reductions, matmul, and WGSL dispatch. | [zenuro-tensor.md](./zenuro-tensor.md) |
| `zenuro-autograd` | [`Zenuro/crates/zenuro-autograd`](../Zenuro/crates/zenuro-autograd) | Dynamic reverse-mode DAG (`Var`), `backward`, `no_grad`, `detach`, and `gradcheck`. | [zenuro-autograd.md](./zenuro-autograd.md) |
| `zenuro-loss` | [`Zenuro/crates/zenuro-loss`](../Zenuro/crates/zenuro-loss) | Differentiable MSE, MAE, BCE, BCEWithLogits, CrossEntropy, and Huber losses. | [zenuro-loss.md](./zenuro-loss.md) |
| `zenuro-optim` | [`Zenuro/crates/zenuro-optim`](../Zenuro/crates/zenuro-optim) | `SGD`, `Adam`, `AdamW`, gradient clipping, and LR schedulers. | [zenuro-optim.md](./zenuro-optim.md) |
| `zenuro-nn` | [`Zenuro/crates/zenuro-nn`](../Zenuro/crates/zenuro-nn) | `Module`, `Sequential`, `Linear`, activation layers, and `Dropout`. | [zenuro-nn.md](./zenuro-nn.md) |
| `zenuro-train` | [`Zenuro/crates/zenuro-train`](../Zenuro/crates/zenuro-train) | `Trainer`, `Loss`, schedulers, gradient clipping, checkpointing, best-weight restore, epoch callbacks, `tracing`, and `predict`. | [zenuro-train.md](./zenuro-train.md) |
| `zenuro-metrics` | [`Zenuro/crates/zenuro-metrics`](../Zenuro/crates/zenuro-metrics) | Classification (`accuracy`, `precision`, `recall`, `f1_score`, `roc_auc`, `confusion_matrix`) and regression (`mae`, `mse`, `rmse`, `r2_score`) metrics. | [zenuro-metrics.md](./zenuro-metrics.md) |
| `zenuro-data` | [`Zenuro/crates/zenuro-data`](../Zenuro/crates/zenuro-data) | `DataFrame` (CSV & Parquet), `DatasetProvenance`, `TensorDataset`, `DataLoader`, and splits. | [zenuro-data.md](./zenuro-data.md) |
| `zenuro-preprocess` | [`Zenuro/crates/zenuro-preprocess`](../Zenuro/crates/zenuro-preprocess) | `StandardScaler`, `MinMaxScaler`, `OneHotEncoder`, `LabelEncoder`, `SimpleImputer`, and JSON-serializable `Pipeline`. | [zenuro-preprocess.md](./zenuro-preprocess.md) |
| `zenuro-stats` | [`Zenuro/crates/zenuro-stats`](../Zenuro/crates/zenuro-stats) | Descriptive stats, Pearson/Spearman correlation, seeded distributions, and hypothesis tests. | [zenuro-stats.md](./zenuro-stats.md) |
| `zenuro-classic` | [`Zenuro/crates/zenuro-classic`](../Zenuro/crates/zenuro-classic) | Linear/Logistic regression, k-NN, KMeans, Decision Tree, Random Forest, GaussianNB, and k-fold CV. | [zenuro-classic.md](./zenuro-classic.md) |
| `zenuro-tokenizer` | [`Zenuro/crates/zenuro-tokenizer`](../Zenuro/crates/zenuro-tokenizer) | `CharTokenizer`, `ByteTokenizer`, and Hugging Face `BpeTokenizer`. | [zenuro-tokenizer.md](./zenuro-tokenizer.md) |
| `zenuro-transformer` | [`Zenuro/crates/zenuro-transformer`](../Zenuro/crates/zenuro-transformer) | `LayerNorm`, `PositionalEncoding`, causal `MultiHeadAttention`, `TransformerBlock`, `SmallLanguageModel`, `KvCache` (`generate_cached`), and sampling. | [zenuro-transformer.md](./zenuro-transformer.md) |
| `zenuro-gpu` | [`Zenuro/crates/zenuro-gpu`](../Zenuro/crates/zenuro-gpu) | `Backend` trait, `CpuBackend` reference, `GpuBuffer`, and `WgpuBackend` WGSL compute kernels. | [zenuro-gpu.md](./zenuro-gpu.md) |
| `zenuro-io` | [`Zenuro/crates/zenuro-io`](../Zenuro/crates/zenuro-io) | Safe checkpoint bundles (`safetensors` + JSON config + validation). | [zenuro-io.md](./zenuro-io.md) |
| `zenuro-infer` | [`Zenuro/crates/zenuro-infer`](../Zenuro/crates/zenuro-infer) | `Predictor` batched `no_grad` inference engine and pure-Rust ONNX importer (`17` operators). | [zenuro-infer.md](./zenuro-infer.md) |
| `zenuro-track` | [`Zenuro/crates/zenuro-track`](../Zenuro/crates/zenuro-track) | Run tracking for configs, seeds, metrics, and artifacts. | [zenuro-track.md](./zenuro-track.md) |
| `zenuro-registry` | [`Zenuro/crates/zenuro-registry`](../Zenuro/crates/zenuro-registry) | Locked atomic model registry, SHA-256 checkpoint verification, dataset/run lineage, and promotion stages. | [zenuro-registry.md](./zenuro-registry.md) |
| `zenuro-monitor` | [`Zenuro/crates/zenuro-monitor`](../Zenuro/crates/zenuro-monitor) | Structured `tracing`, Prometheus exposition (`p50`/`p95`/`p99`), and mean/variance drift checks. | [zenuro-monitor.md](./zenuro-monitor.md) |
| `zenuro-serve` | [`Zenuro/crates/zenuro-serve`](../Zenuro/crates/zenuro-serve) | Axum + Tokio HTTP server (`/health`, `/predict`, `/metrics`) with `spawn_blocking`, batch window, auth, timeouts, body limits, and graceful shutdown. | [zenuro-serve.md](./zenuro-serve.md) |
| `zenuro-cli` | [`Zenuro/apps/zenuro-cli`](../Zenuro/apps/zenuro-cli) | `zenuro` CLI (`train`, `eval`, `predict`, `register`, `export`, `serve`). | [zenuro-cli.md](./zenuro-cli.md) |
| `zenuro-quant` | [`Zenuro/crates/zenuro-quant`](../Zenuro/crates/zenuro-quant) | Symmetric per-tensor/per-channel `int8` and packed `int4` quantization plus `QuantizedLinear`. | [zenuro-quant.md](./zenuro-quant.md) |
| `zenuro-dist` | [`Zenuro/crates/zenuro-dist`](../Zenuro/crates/zenuro-dist) | Single-node multi-worker data-parallel training & gradient all-reduce. | [zenuro-dist.md](./zenuro-dist.md) |
| `zenuro-vision` | [`Zenuro/crates/zenuro-vision`](../Zenuro/crates/zenuro-vision) | Image loading (`image`), `Conv2d` (gradcheck-verified), `MaxPool2d`, `AvgPool2d`, `BatchNorm2d`, and `Flatten`. | [zenuro-vision.md](./zenuro-vision.md) |
| `zenuro-nlp` | [`Zenuro/crates/zenuro-nlp`](../Zenuro/crates/zenuro-nlp) | Padded batch encoding (`TextPipeline`) and `TextGenerator`. | [zenuro-nlp.md](./zenuro-nlp.md) |
| `zenuro-plot` | [`Zenuro/crates/zenuro-plot`](../Zenuro/crates/zenuro-plot) | Loss & metric SVG plots powered by `plotters`. | [zenuro-plot.md](./zenuro-plot.md) |

Additional docs:
- [environment.md](./environment.md) — Target platforms, toolchain, CPU, and GPU environment.
- [journal.md](./journal.md) — Engineering milestones journal.
- [design/numerics.md](./design/numerics.md) — Array, tensor, dtype, and tolerance specification.
- [benchmarks.md](./benchmarks.md) — Criterion baseline, CPU optimization, GPU, data, inference, and quantization benchmarks.
- [decisions/000-naming.md](./decisions/000-naming.md) — `crates.io` naming availability check.
- [decisions/001-numerics.md](./decisions/001-numerics.md) — Row-major layout and floating-point tolerance policy.
- [decisions/002-autograd-design.md](./decisions/002-autograd-design.md) — Autograd graph architecture decision record.
- [decisions/003-data-engine.md](./decisions/003-data-engine.md) — Data engine (`csv` + `arrow`/`parquet` vs `polars`) decision record.
- [decisions/004-tokenizer-bpe.md](./decisions/004-tokenizer-bpe.md) — Tokenizer & BPE strategy decision record.
- [decisions/005-gpu-backend.md](./decisions/005-gpu-backend.md) — Backend abstraction & `wgpu` WGSL GPU stack decision record.
- [decisions/006-onnx-runtime.md](./decisions/006-onnx-runtime.md) — ONNX interoperability decision record (`tract` vs `ort` vs pure-Rust).

---

## Core Design Principles

1. **No Panics on Invalid Shapes or Devices**
   All shape mismatches, broadcast incompatibilities, out-of-bounds indices, invalid axes, division by zero, and unavailable devices return explicit `zenuro_core::Result<T>` errors (`ZenuroError`).
2. **Explicit Device Policy (`Auto` / `Cpu` / `Gpu(index)`)**
   Tensors resolve `Device::Auto` by checking the `ZENURO_DEVICE` environment variable and defaulting to `Device::Cpu` unless `ZENURO_DEVICE=gpu:N` is explicitly set (preventing silent `f32` precision drift during CPU `f64` autograd). Calling `.on(Device::gpu(0))` places tensors directly on `GpuBuffer` via `WgpuBackend`.
3. **Deterministic Reproducibility**
   Random tensor generation, weight initialization, and `Trainer` mini-batch shuffling accept explicit `u64` seeds, and `RunConfig` stores experiment seed and device configuration.
4. **Standard Numerical Tolerance Policy**
   `Tolerance::F32_DEFAULT` (`atol: 1e-5, rtol: 1e-4`) and `Tolerance::F64_DEFAULT` (`atol: 1e-10, rtol: 1e-8`) provide consistent floating-point comparisons across tests and gradient checks.

---

## Quick Start

### Building & Testing

Run commands from `Zenuro/` (or pass `--manifest-path Zenuro/Cargo.toml`):

```bash
cargo check --workspace
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo fmt --all --check
```

### Running Training Examples

```bash
cargo run -p zenuro --example xor
cargo run -p zenuro --example linear_regression
cargo run -p zenuro --example logistic_regression
cargo run -p zenuro --example mlp_tabular
```

### Controlling Device Selection via Environment

```bash
ZENURO_DEVICE=cpu cargo test --workspace
ZENURO_DEVICE=gpu:0 cargo run -p zenuro --example xor
```

---

## End-to-End Example (XOR in Rust)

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
