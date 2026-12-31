//! Umbrella crate re-exporting Zenuro's crates behind Cargo feature flags (`data`, `nn`, `classic`, `full`).
//!
//! ```rust
//! use zenuro::prelude::*;
//!
//! # fn main() -> Result<()> {
//! let x = tensor(&[1.0, 2.0, 3.0, 4.0], &[2, 2])?;
//! let doubled = x.add(&x)?;
//! assert_eq!(doubled.as_slice(), &[2.0, 4.0, 6.0, 8.0]);
//! # Ok(())
//! # }
//! ```

pub mod prelude;

pub use prelude::tensor;
#[cfg(feature = "nn")]
pub use zenuro_autograd as autograd;
#[cfg(feature = "classic")]
pub use zenuro_classic as classic;
pub use zenuro_core as core;
#[cfg(feature = "data")]
pub use zenuro_data as data;
#[cfg(feature = "extras")]
pub use zenuro_dist as dist;
#[cfg(feature = "gpu")]
pub use zenuro_gpu as gpu;
#[cfg(feature = "io")]
pub use zenuro_infer as infer;
#[cfg(feature = "io")]
pub use zenuro_io as io;
#[cfg(feature = "nn")]
pub use zenuro_loss as loss;
pub use zenuro_math as math;
#[cfg(feature = "classic")]
pub use zenuro_metrics as metrics;
#[cfg(feature = "prod")]
pub use zenuro_monitor as monitor;
#[cfg(feature = "extras")]
pub use zenuro_nlp as nlp;
#[cfg(feature = "nn")]
pub use zenuro_nn as nn;
#[cfg(feature = "nn")]
pub use zenuro_optim as optim;
#[cfg(feature = "extras")]
pub use zenuro_plot as plot;
#[cfg(feature = "data")]
pub use zenuro_preprocess as preprocess;
#[cfg(feature = "extras")]
pub use zenuro_quant as quant;
#[cfg(feature = "prod")]
pub use zenuro_registry as registry;
#[cfg(feature = "prod")]
pub use zenuro_serve as serve;
#[cfg(feature = "data")]
pub use zenuro_stats as stats;
pub use zenuro_tensor as tensor;
#[cfg(feature = "transformer")]
pub use zenuro_tokenizer as tokenizer;
#[cfg(feature = "prod")]
pub use zenuro_track as track;
#[cfg(feature = "nn")]
pub use zenuro_train as train;
#[cfg(feature = "transformer")]
pub use zenuro_transformer as transformer;
#[cfg(feature = "extras")]
pub use zenuro_vision as vision;
