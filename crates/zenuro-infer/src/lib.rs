//! Checkpoint-based no-grad batched inference engine and ONNX importer for Zenuro.
//!
//! ```rust
//! use zenuro_infer::{encode_onnx_mlp, OnnxModel};
//! use zenuro_tensor::Tensor;
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let w = Tensor::from_slice(&[2.0, -1.0], &[2, 1])?;
//! let b = Tensor::from_slice(&[0.5], &[1])?;
//! let bytes = encode_onnx_mlp(&[("fc", &w, &b, Some("Relu"))], "x", "y");
//! let onnx = OnnxModel::from_bytes(&bytes)?;
//! let out = onnx.run(&[("x", Tensor::from_slice(&[1.0, 0.5], &[1, 2])?)])?;
//! assert!((out.as_slice()[0] - 2.0).abs() < 1e-12);
//! # Ok(())
//! # }
//! ```

pub mod engine;
pub mod onnx;

pub use engine::{InferError, InferResult, Predictor};
pub use onnx::{encode_onnx_mlp, OnnxModel, SUPPORTED_ONNX_OPS};
