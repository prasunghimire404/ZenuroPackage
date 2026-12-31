//! Differentiable loss functions for Zenuro.
//!
//! ```rust
//! use zenuro_autograd::Var;
//! use zenuro_loss::mse_loss;
//! use zenuro_tensor::Tensor;
//!
//! # fn main() -> zenuro_core::Result<()> {
//! let pred = Var::new(Tensor::from_slice(&[2.0, 4.0], &[2])?, true);
//! let target = Var::new(Tensor::from_slice(&[1.0, 2.0], &[2])?, false);
//! let loss = mse_loss(&pred, &target)?;
//! assert!((loss.data().item()? - 2.5).abs() < 1e-12);
//! # Ok(())
//! # }
//! ```

pub mod losses;

pub use losses::{
    bce_loss, bce_with_logits_loss, cross_entropy_loss, huber_loss, mae_loss, mse_loss,
};
