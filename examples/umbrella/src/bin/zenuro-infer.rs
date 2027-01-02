use zenuro::prelude::*;

fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let model = Sequential::new().add(Linear::with_seed(2, 1, 1)?);
    let metadata = CheckpointMetadata::new("linear", 1, serde_json::json!({}));
    let predictor = Predictor::new(model, Some(metadata));
    println!("{}", predictor.predict(&Tensor::ones(&[1, 2]))?);
    Ok(())
}
