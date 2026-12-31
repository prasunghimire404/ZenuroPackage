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

    let out_ids = model.generate(
        &[1, 2, 3],
        5,
        SamplingStrategy::TopK {
            k: 4,
            temperature: 0.8,
        },
        Some(7),
    )?;
    println!("Generated token IDs: {out_ids:?}");
    Ok(())
}
