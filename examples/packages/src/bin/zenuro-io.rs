use zenuro_io::{save_bundle, CheckpointMetadata};
use zenuro_nn::{Linear, Sequential};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = Sequential::new().add(Linear::with_seed(2, 1, 1)?);
    let metadata = CheckpointMetadata::new("linear", 1, serde_json::json!({}));
    save_bundle("output/checkpoint", &model, &metadata)?;
    println!("saved to output/checkpoint");
    Ok(())
}
