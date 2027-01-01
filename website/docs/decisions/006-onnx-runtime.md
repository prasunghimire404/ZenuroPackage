# ADR 006: ONNX Interoperability Strategy (`tract` vs `ort` vs Minimal Protobuf Importer)

## Evaluation
- **`ort`:** Wraps Microsoft's native C/C++ ONNX Runtime; broad operator coverage and fast CPU/GPU execution, but requires downloading/linking native prebuilt binaries (`libonnxruntime`), complicating pure-Rust cross-platform builds.
- **`tract` (`tract-onnx`):** Pure-Rust ONNX importer/executor; zero C++ dependencies, good core operator coverage, moderate compile-time dependency footprint.
- **Pure-Rust Wire-Format Importer (`zenuro-infer::onnx`):** Zero external protobuf/native dependencies (~250 lines decoding `ModelProto` -> `GraphProto` -> `NodeProto` / `TensorProto`), executing layers directly on `zenuro-tensor`.

## Decision
1. Prefer `tract` (`tract-onnx`) over `ort` for full pure-Rust operator coverage when external runtime parity is needed.
2. Ship a self-contained pure-Rust ONNX `.onnx` binary protobuf importer in `zenuro-infer::onnx` for MLP / linear / elementwise graphs (`MatMul`, `Gemm`, `Add`, `Sub`, `Mul`, `Relu`, `Sigmoid`, `Tanh`, `Softmax`, `Identity`) with explicit `Unsupported` errors for unimplemented operators, keeping default builds fast and C++-free.
