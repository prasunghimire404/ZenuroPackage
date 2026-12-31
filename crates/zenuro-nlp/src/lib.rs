//! High-level text tokenization, batch encoding, and generation pipelines for Zenuro.
//!
//! ```rust
//! use zenuro_nlp::TextPipeline;
//! use zenuro_tokenizer::ByteTokenizer;
//!
//! # fn main() -> zenuro_core::Result<()> {
//! let tok = ByteTokenizer::new();
//! let pipe = TextPipeline::new(&tok, 0);
//! let batch = pipe.encode_batch(&["hi", "zenuro"], None)?;
//! assert_eq!(batch.shape(), &[2, 5]);
//! # Ok(())
//! # }
//! ```

pub mod pipeline;

pub use pipeline::{encode_padded_batch, TextGenerator, TextPipeline};
