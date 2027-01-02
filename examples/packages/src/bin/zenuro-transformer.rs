use zenuro_transformer::{SamplingStrategy, SmallLanguageModel, TransformerConfig};

fn main() -> zenuro_core::Result<()> {
    let config = TransformerConfig {
        vocab_size: 32,
        d_model: 16,
        n_heads: 2,
        n_layers: 1,
        d_ff: 32,
        max_seq_len: 16,
        dropout: 0.0,
        seed: Some(42),
    };
    let mut model = SmallLanguageModel::new(config)?;
    let ids = model.generate(&[1, 2, 3], 5, SamplingStrategy::Greedy, Some(7))?;
    println!("{ids:?}");
    Ok(())
}
