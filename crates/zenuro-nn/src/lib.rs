//! Neural network modules, layers, and Sequential container for Zenuro.
//!
//! ```rust
//! use zenuro_autograd::Var;
//! use zenuro_nn::{Linear, Module, ReLU, Sequential};
//! use zenuro_tensor::Tensor;
//!
//! # fn main() -> zenuro_core::Result<()> {
//! let net = Sequential::new()
//!     .add(Linear::with_seed(2, 4, 7)?)
//!     .add(ReLU)
//!     .add(Linear::with_seed(4, 1, 8)?);
//! let x = Var::new(Tensor::from_slice(&[0.5, -1.0, 1.5, 2.0], &[2, 2])?, false);
//! let y = net.forward(&x)?;
//! assert_eq!(y.shape(), vec![2, 1]);
//! # Ok(())
//! # }
//! ```

pub mod init;
pub mod layers;
pub mod module;
pub mod sequential;

pub use layers::{Dropout, Embedding, Linear, ReLU, Sigmoid, Softmax, Tanh, GELU};
pub use module::Module;
pub use sequential::Sequential;
