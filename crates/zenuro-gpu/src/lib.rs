//! GPU backend abstraction and wgpu WGSL compute kernels for Zenuro.
//!
//! ```rust
//! use zenuro_gpu::{Backend, CpuBackend};
//!
//! # fn main() -> zenuro_core::Result<()> {
//! let backend = CpuBackend::new();
//! let sum = backend.add(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0])?;
//! assert_eq!(sum, vec![5.0, 7.0, 9.0]);
//! # Ok(())
//! # }
//! ```

pub mod backend;
pub mod buffer;
pub mod shaders;
pub mod wgpu_backend;

pub use backend::{Backend, CpuBackend};
pub use buffer::GpuBuffer;
pub use wgpu_backend::WgpuBackend;
