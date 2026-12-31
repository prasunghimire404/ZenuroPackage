//! Safe checkpoint serialization, validation, and model I/O via Safetensors + Serde.
//!
//! ```rust
//! use zenuro_io::checkpoint::serialize_checkpoint_bytes;
//! use zenuro_io::{load_checkpoint_bytes, CheckpointMetadata};
//! use zenuro_nn::Linear;
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let layer = Linear::with_seed(2, 1, 42)?;
//! let meta = CheckpointMetadata::new("linear", 42, serde_json::json!({ "in": 2, "out": 1 }));
//! let bytes = serialize_checkpoint_bytes(&layer, &meta)?;
//! let loaded = load_checkpoint_bytes(&bytes)?;
//! assert_eq!(loaded.metadata.architecture, "linear");
//! assert_eq!(loaded.tensors.len(), 2);
//! # Ok(())
//! # }
//! ```

pub mod checkpoint;

pub use checkpoint::{
    load_bundle, load_checkpoint_bytes, load_checkpoint_file, load_module_from_checkpoint,
    save_bundle, save_checkpoint, CheckpointMetadata, IoError, IoResult, LoadedCheckpoint,
    CHECKPOINT_FORMAT_VERSION, MAX_CHECKPOINT_BYTES, MAX_HEADER_BYTES,
};
