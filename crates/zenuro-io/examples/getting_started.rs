use zenuro_core::Device;
use zenuro_io::{load_bundle, save_bundle, CheckpointMetadata};
use zenuro_nn::{Linear, Sequential, Tanh};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = Sequential::new()
        .add(Linear::with_seed(2, 4, 10)?)
        .add(Tanh)
        .add(Linear::with_seed(4, 1, 11)?);
    let meta = CheckpointMetadata::new("xor_mlp", 42, serde_json::json!({ "hidden": 4 }));
    save_bundle("checkpoints/xor", &model, &meta)?;

    let mut restored = Sequential::new()
        .add(Linear::with_seed(2, 4, 99)?)
        .add(Tanh)
        .add(Linear::with_seed(4, 1, 98)?);
    load_bundle("checkpoints/xor", &mut restored, Device::Cpu)?;
    Ok(())
}
