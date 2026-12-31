//! Optimizers, gradient clipping, and learning-rate schedulers for Zenuro.
//!
//! ```rust
//! use zenuro_autograd::Var;
//! use zenuro_optim::{Optimizer, SGD};
//! use zenuro_tensor::Tensor;
//!
//! # fn main() -> zenuro_core::Result<()> {
//! let w = Var::param(Tensor::from_slice(&[2.0], &[1])?);
//! w.mul(&w)?.sum_all().backward()?;
//! let mut opt = SGD::new(vec![w.clone()], 0.25);
//! opt.step()?;
//! assert!((w.data().as_slice()[0] - 1.0).abs() < 1e-12);
//! # Ok(())
//! # }
//! ```

pub mod adam;
pub mod clip;
pub mod optimizer;
pub mod scheduler;
pub mod sgd;

pub use adam::{Adam, AdamW};
pub use clip::{clip_grad_norm, clip_grad_value};
pub use optimizer::Optimizer;
pub use scheduler::{CosineAnnealingLR, LrScheduler, StepLR, WarmupLR};
pub use sgd::SGD;
