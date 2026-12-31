//! Foundational types, errors, data types, and device definitions for Zenuro.
//!
//! ```rust
//! use zenuro_core::{DType, Device, RunConfig};
//!
//! let cfg = RunConfig::default();
//! assert_eq!(cfg.seed, 42);
//! assert_eq!(DType::F64.size_in_bytes(), 8);
//! assert!(Device::Cpu.is_cpu());
//! ```

pub mod config;
pub mod device;
pub mod dtype;
pub mod error;

pub use config::{RunConfig, Tolerance};
pub use device::Device;
pub use dtype::DType;
pub use error::{Error, Result, ZenuroError};

/// Common imports for downstream Zenuro crates and users.
pub mod prelude {
    pub use crate::config::{RunConfig, Tolerance};
    pub use crate::device::Device;
    pub use crate::dtype::DType;
    pub use crate::error::{Error, Result, ZenuroError};
}
