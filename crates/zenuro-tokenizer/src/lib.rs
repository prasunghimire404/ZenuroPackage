//! Character, byte-level, and BPE tokenizers for Zenuro.
//!
//! ```rust
//! use zenuro_tokenizer::{ByteTokenizer, Tokenizer};
//!
//! # fn main() -> zenuro_core::Result<()> {
//! let tok = ByteTokenizer::new();
//! let ids = tok.encode("zenuro")?;
//! assert_eq!(tok.decode(&ids)?, "zenuro");
//! # Ok(())
//! # }
//! ```

pub mod bpe;
pub mod byte_tokenizer;
pub mod char_tokenizer;
pub mod traits;

pub use bpe::BpeTokenizer;
pub use byte_tokenizer::ByteTokenizer;
pub use char_tokenizer::CharTokenizer;
pub use traits::Tokenizer;
