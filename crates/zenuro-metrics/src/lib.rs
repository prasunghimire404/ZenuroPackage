//! Classification and regression evaluation metrics for Zenuro.
//!
//! ```rust
//! use zenuro_metrics::{accuracy, mse};
//!
//! # fn main() -> zenuro_core::Result<()> {
//! assert!((accuracy(&[1, 0, 1], &[1, 1, 1])? - (2.0 / 3.0)).abs() < 1e-12);
//! assert!((mse(&[1.0, 3.0], &[1.0, 5.0])? - 2.0).abs() < 1e-12);
//! # Ok(())
//! # }
//! ```

pub mod classification;
pub mod regression;

pub use classification::{accuracy, confusion_matrix, f1_score, precision, recall, roc_auc};
pub use regression::{mae, mse, r2_score, rmse};
