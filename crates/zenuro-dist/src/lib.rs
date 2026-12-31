//! Multi-worker data-parallel gradient synchronization for Zenuro.
//!
//! ```rust
//! use zenuro_dist::allreduce_average_grads;
//! use zenuro_tensor::Tensor;
//!
//! # fn main() -> zenuro_core::Result<()> {
//! let g0 = vec![Some(Tensor::from_slice(&[2.0, 4.0], &[2])?)];
//! let g1 = vec![Some(Tensor::from_slice(&[4.0, 8.0], &[2])?)];
//! let avg = allreduce_average_grads(&[g0, g1], &[1.0, 1.0])?;
//! assert_eq!(avg[0].as_slice(), &[3.0, 6.0]);
//! # Ok(())
//! # }
//! ```

pub mod parallel;

pub use parallel::{allreduce_average_grads, DataParallelStepReport, DataParallelTrainer};
