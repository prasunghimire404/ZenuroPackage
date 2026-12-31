//! Reverse-mode automatic differentiation for Zenuro tensors.
//!
//! ```rust
//! use zenuro_autograd::Var;
//! use zenuro_tensor::Tensor;
//!
//! # fn main() -> zenuro_core::Result<()> {
//! let x = Var::new(Tensor::from_slice(&[2.0, -3.0], &[2])?, true);
//! let y = x.mul(&x)?.sum_all();
//! y.backward()?;
//! let grad = x.grad().expect("gradient recorded");
//! assert_eq!(grad.as_slice(), &[4.0, -6.0]);
//! # Ok(())
//! # }
//! ```

pub mod gradcheck;
pub mod ops;
pub mod var;

pub use gradcheck::gradcheck;
pub use var::{is_grad_enabled, no_grad, Var};
