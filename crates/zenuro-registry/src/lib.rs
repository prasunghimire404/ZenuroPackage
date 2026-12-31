//! Local model registry tracking versions, SHA-256 integrity, lineage, and promotion stages.
//!
//! ```rust
//! use zenuro_registry::sha256_hex;
//!
//! let digest = sha256_hex(b"zenuro");
//! assert_eq!(digest.len(), 64);
//! ```

pub mod registry;

pub use registry::{
    compute_checkpoint_sha256, sha256_hex, ModelLineage, ModelRegistry, ModelStage, ModelVersion,
    RegistryError, RegistryResult,
};
