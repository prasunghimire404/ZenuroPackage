//! High-level training loop, callbacks, checkpointing, schedulers, clipping, and inference helpers for Zenuro.
//!
//! ```rust
//! use zenuro_nn::{Linear, Module};
//! use zenuro_tensor::Tensor;
//! use zenuro_train::{Loss, Trainer};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let x = Tensor::from_slice(&[1.0, 2.0, 3.0], &[3, 1])?;
//! let y = Tensor::from_slice(&[2.0, 4.0, 6.0], &[3, 1])?;
//! let mut model = Linear::with_seed(1, 1, 11)?;
//! let history = Trainer::adam(&mut model, 0.1, Loss::Mse)
//!     .epochs(30)
//!     .clip_grad_norm(1.0)
//!     .fit(&x, &y)?;
//! assert!(history.train_losses.last().copied().unwrap_or(f64::INFINITY) < history.train_losses[0]);
//! assert_eq!(model.parameters().len(), 2);
//! # Ok(())
//! # }
//! ```

pub mod loss;
pub mod trainer;

pub use loss::Loss;
pub use trainer::{predict, EpochMetrics, TrainHistory, Trainer};
