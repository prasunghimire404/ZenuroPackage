# `zenuro-infer`

**Path:** [`Zenuro/crates/zenuro-infer`](../Zenuro/crates/zenuro-infer)

`zenuro-infer` provides a `no_grad` inference engine (`Predictor<M>`) for validated Zenuro checkpoints plus a pure-Rust binary ONNX importer/executor (`OnnxModel`).

See [ADR 006: ONNX Interoperability Strategy](./decisions/006-onnx-runtime.md) for the `tract` vs `ort` vs pure-Rust importer evaluation.

---

## Exports

- **`Predictor<M: Module>`:**
  - `Predictor::new(model, metadata)` (places model in `eval()` mode)
  - `Predictor::from_checkpoint(path, model, device)`
  - `predict(&self, input: &Tensor) -> InferResult<Tensor>` (executes inside `zenuro_autograd::no_grad`)
  - `predict_batched(&self, inputs: &Tensor, batch_size: usize) -> InferResult<Tensor>`
- **`OnnxModel` (`onnx` module):**
  - `OnnxModel::from_file(path)` / `OnnxModel::from_bytes(bytes)`
  - `run(&self, inputs: &[(&str, Tensor)]) -> InferResult<Tensor>`
  - `encode_onnx_mlp(...)`

### Supported ONNX Operators & Gaps

- **Supported (`SUPPORTED_ONNX_OPS`):** `Identity`, `Add`, `Sub`, `Mul`, `MatMul`, `Gemm` (`alpha`, `beta`, `transA`, `transB`), `Relu`, `Sigmoid`, `Tanh`, `Softmax`, `Clip`, `Reshape`, `Flatten`, `Transpose`, `Gather`, `LayerNormalization`, `Conv`.
- **Known Gaps:** Control flow (`Loop`, `If`), max/average pooling nodes, and recurrent layers return explicit `InferError::UnsupportedOnnxOp`.

---

## Benchmarks

Run latency & throughput benchmarks across batch sizes (`1, 32, 128`):

```bash
cargo bench --manifest-path Zenuro/Cargo.toml -p zenuro-infer --bench infer_bench -- --warm-up-time 1 --measurement-time 1 --noplot
```
