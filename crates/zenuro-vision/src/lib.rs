//! Image loading/transforms, 2D convolution, pooling, and batch norm for Zenuro vision workflows.
//!
//! ```rust
//! use zenuro_autograd::Var;
//! use zenuro_nn::Module;
//! use zenuro_tensor::Tensor;
//! use zenuro_vision::MaxPool2d;
//!
//! # fn main() -> zenuro_core::Result<()> {
//! let pool = MaxPool2d::new(2, 2)?;
//! let x = Var::new(Tensor::arange(1.0, 17.0, 1.0)?.reshape(&[1, 1, 4, 4])?, false);
//! let y = pool.forward(&x)?;
//! assert_eq!(y.shape(), vec![1, 1, 2, 2]);
//! # Ok(())
//! # }
//! ```

pub mod conv;
pub mod io;

pub use conv::{AvgPool2d, BatchNorm2d, Conv2d, Flatten, MaxPool2d};
pub use io::{image_bytes_to_chw, load_image_chw};
