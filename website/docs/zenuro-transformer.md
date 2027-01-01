# `zenuro-transformer`

**Path:** [`Zenuro/crates/zenuro-transformer`](../Zenuro/crates/zenuro-transformer)

`zenuro-transformer` implements sinusoidal positional encodings, scaled dot-product attention, causal masking, multi-head attention, `LayerNorm`, `FeedForward`, `TransformerBlock`, `SmallLanguageModel` (with checkpoint save/load), and token sampling (`Greedy`, `Temperature`, `TopK`, `TopP`).

## Dependencies

- `zenuro-core`, `zenuro-tensor`, `zenuro-autograd`, `zenuro-nn`, `rand`, `serde`, `serde_json`

---

## Modules & Exports

- `norm` -> `LayerNorm`
- `positional` -> `PositionalEncoding`, `sinusoidal_positional_encoding`
- `attention` -> `causal_mask`, `scaled_dot_product_attention`, `MultiHeadAttention`, `LayerKvCache`
- `block` -> `FeedForward`, `TransformerBlock`
- `sampling` -> `SamplingStrategy`, `sample_next_token`
- `model` -> `SmallLanguageModel`, `TransformerConfig`, `KvCache` (`forward_tokens_with_cache`, `generate_cached`)

---

## Usage Example

```rust
use zenuro_core::{Device, Result};
use zenuro_nn::Module;
use zenuro_transformer::{SamplingStrategy, SmallLanguageModel, TransformerConfig};

fn main() -> Result<()> {
    let cfg = TransformerConfig {
        vocab_size: 32,
        d_model: 16,
        n_heads: 2,
        n_layers: 2,
        d_ff: 32,
        max_seq_len: 16,
        dropout: 0.0,
        seed: Some(42),
    };
    let mut model = SmallLanguageModel::new(cfg)?;
    model.to(Device::Cpu)?;

    let out_ids = model.generate(&[1, 2, 3], 5, SamplingStrategy::TopK { k: 4, temperature: 0.8 }, Some(7))?;
    println!("Generated token IDs: {out_ids:?}");
    Ok(())
}
```
