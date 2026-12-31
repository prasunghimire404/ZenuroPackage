//! Feature scaling, encoding, imputation, and serializable pipelines for Zenuro.
//!
//! ```rust
//! use zenuro_preprocess::{StandardScaler, Transformer};
//! use zenuro_tensor::Tensor;
//!
//! # fn main() -> zenuro_core::Result<()> {
//! let x = Tensor::from_slice(&[1.0, 10.0, 3.0, 20.0], &[2, 2])?;
//! let mut scaler = StandardScaler::new();
//! let scaled = scaler.fit_transform(&x)?;
//! assert!(scaled.get(&[0, 0])?.abs() < 2.0);
//! # Ok(())
//! # }
//! ```

pub mod encoders;
pub mod imputer;
pub mod pipeline;
pub mod scalers;
pub mod traits;

pub use encoders::{LabelEncoder, OneHotEncoder};
pub use imputer::{ImputeStrategy, SimpleImputer};
pub use pipeline::{Pipeline, PreprocessStep};
pub use scalers::{MinMaxScaler, StandardScaler};
pub use traits::Transformer;
