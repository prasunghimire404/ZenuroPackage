//! Classical machine learning models and cross-validation for Zenuro.
//!
//! ```rust
//! use zenuro_classic::{LinearRegression, LinearSolver, Regressor};
//! use zenuro_tensor::Tensor;
//!
//! # fn main() -> zenuro_core::Result<()> {
//! let x = Tensor::from_slice(&[1.0, 2.0, 3.0, 4.0], &[4, 1])?;
//! let y = Tensor::from_slice(&[3.0, 5.0, 7.0, 9.0], &[4])?;
//! let mut lr = LinearRegression::new(LinearSolver::ClosedForm { ridge: 1e-10 });
//! lr.fit(&x, &y)?;
//! assert!((lr.predict(&x)?.as_slice()[0] - 3.0).abs() < 1e-6);
//! # Ok(())
//! # }
//! ```

pub mod cv;
pub mod kmeans;
pub mod knn;
pub mod linear;
pub mod naive_bayes;
pub mod traits;
pub mod tree;

pub use cv::{k_fold_cv_classifier, k_fold_cv_regressor};
pub use kmeans::KMeans;
pub use knn::{KNNClassifier, KNNRegressor};
pub use linear::{LinearRegression, LinearSolver, LogisticRegression};
pub use naive_bayes::GaussianNB;
pub use traits::{Classifier, Clusterer, Regressor};
pub use tree::{DecisionTreeClassifier, RandomForestClassifier};
