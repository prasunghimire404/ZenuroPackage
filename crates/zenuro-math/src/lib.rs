//! Low-level vector and matrix numerical primitives for Zenuro.
//!
//! ```rust
//! use zenuro_math::dot;
//!
//! # fn main() -> zenuro_core::Result<()> {
//! assert_eq!(dot(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0])?, 32.0);
//! # Ok(())
//! # }
//! ```

pub mod matrix;
pub mod vector;

pub use matrix::{matmul, matvec, transpose, Matrix};
pub use vector::{axpy, dot, norm_l1, norm_l2, Vector};
