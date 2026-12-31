//! Transformer building blocks, causal attention, sampling, and small language models for Zenuro.
//!
//! ```rust
//! use zenuro_transformer::{SamplingStrategy, SmallLanguageModel, TransformerConfig};
//!
//! # fn main() -> zenuro_core::Result<()> {
//! let cfg = TransformerConfig {
//!     vocab_size: 16, d_model: 8, n_heads: 2, n_layers: 1,
//!     d_ff: 16, max_seq_len: 12, dropout: 0.0, seed: Some(1),
//! };
//! let mut slm = SmallLanguageModel::new(cfg)?;
//! let a = slm.generate(&[1, 2], 3, SamplingStrategy::Greedy, Some(1))?;
//! let b = slm.generate_cached(&[1, 2], 3, SamplingStrategy::Greedy, Some(1))?;
//! assert_eq!(a, b);
//! # Ok(())
//! # }
//! ```

pub mod attention;
pub mod block;
pub mod model;
pub mod norm;
pub mod positional;
pub mod sampling;

pub use attention::{causal_mask, scaled_dot_product_attention, LayerKvCache, MultiHeadAttention};
pub use block::{FeedForward, TransformerBlock};
pub use model::{KvCache, SmallLanguageModel, TransformerConfig};
pub use norm::LayerNorm;
pub use positional::{sinusoidal_positional_encoding, PositionalEncoding};
pub use sampling::{sample_next_token, SamplingStrategy};
