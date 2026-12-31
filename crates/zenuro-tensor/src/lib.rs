//! N-dimensional tensor storage, shape/stride metadata, and numerical operations for Zenuro.
//!
//! ```rust
//! use zenuro_tensor::Tensor;
//!
//! # fn main() -> zenuro_core::Result<()> {
//! let a = Tensor::from_slice(&[1.0, 2.0, 3.0, 4.0], &[2, 2])?;
//! let b = Tensor::from_slice(&[5.0, 6.0, 7.0, 8.0], &[2, 2])?;
//! let c = a.matmul(&b)?;
//! assert_eq!(c.shape(), &[2, 2]);
//! assert_eq!(c.as_slice(), &[19.0, 22.0, 43.0, 50.0]);
//! # Ok(())
//! # }
//! ```

pub mod concat;
pub mod device_discovery;
pub mod display;
pub mod index;
pub mod ops;
pub mod shape;
pub mod tensor;

pub use concat::{cat, stack};
pub use device_discovery::{available_devices, DeviceInfo};
pub use index::Slice;
pub use tensor::Tensor;
