//! Symmetric int8/int4 per-tensor and per-channel quantization for Zenuro.
//!
//! ```rust
//! use zenuro_quant::{quantize_int4, quantize_int8};
//! use zenuro_tensor::Tensor;
//!
//! # fn main() -> zenuro_core::Result<()> {
//! let w = Tensor::from_slice(&[-1.5, 0.0, 1.5, 3.0], &[2, 2])?;
//! let q8 = quantize_int8(&w)?;
//! let q4 = quantize_int4(&w)?;
//! assert!(q4.compression_ratio_vs_f64() > q8.int8_bytes() as f64 / 4.0);
//! # Ok(())
//! # }
//! ```

pub mod quant;

pub use quant::{
    quantize_int4, quantize_int8, quantize_int8_per_channel, quantized_linear, QuantMetrics,
    QuantizedInt4Tensor, QuantizedLinear, QuantizedPerChannel, QuantizedTensor,
};
