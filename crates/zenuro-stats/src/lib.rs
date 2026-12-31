//! Descriptive statistics, correlation, seeded distributions, and hypothesis tests for Zenuro.
//!
//! ```rust
//! use zenuro_stats::{mean, std_dev};
//!
//! # fn main() -> zenuro_core::Result<()> {
//! let xs = [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0];
//! assert!((mean(&xs)? - 5.0).abs() < 1e-12);
//! assert!((std_dev(&xs, 0)? - 2.0).abs() < 1e-12);
//! # Ok(())
//! # }
//! ```

pub mod descriptive;
pub mod distributions;
pub mod tests;

pub use descriptive::{mean, median, pearson_corr, quantile, spearman_corr, std_dev, variance};
pub use distributions::{sample_bernoulli, sample_exponential, sample_normal, sample_uniform};
pub use tests::{chi_square_gof, t_test_one_sample, t_test_two_sample, TestResult};
