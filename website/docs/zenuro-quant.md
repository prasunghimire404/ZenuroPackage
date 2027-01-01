# `zenuro-quant`

**Path:** [`Zenuro/crates/zenuro-quant`](../Zenuro/crates/zenuro-quant)

Symmetric per-tensor `int8`, per-channel `int8`, and packed `int4` quantization/dequantization with compression & error metrics and `QuantizedLinear` integer-accumulated forward pass.

## Exports
- `QuantizedTensor` (`from_tensor`, `dequantize`, `int8_bytes`, `evaluate_error -> QuantMetrics`)
- `quantize_int8(&Tensor)`
- `QuantizedPerChannel` & `quantize_int8_per_channel(&Tensor, axis)`
- `QuantizedInt4Tensor` (`dequantize`, `compression_ratio_vs_f64`) & `quantize_int4(&Tensor)`
- `QuantizedLinear` (`from_linear`, `forward`)
- `quantized_linear(x, weight_q, bias)`

## Benchmarks
Run `quant_bench` comparing `f64` vs `int8` linear inference:
```bash
cargo bench --manifest-path Zenuro/Cargo.toml -p zenuro-quant --bench quant_bench -- --warm-up-time 1 --measurement-time 1 --noplot
```
