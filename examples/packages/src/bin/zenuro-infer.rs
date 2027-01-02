use zenuro_infer::Predictor;
use zenuro_io::CheckpointMetadata;
use zenuro_nn::{Linear, Sequential};
use zenuro_tensor::Tensor;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = Sequential::new().add(Linear::with_seed(2, 1, 1)?);
    let metadata = CheckpointMetadata::new("linear", 1, serde_json::json!({}));
    let predictor = Predictor::new(model, Some(metadata));
    println!("{}", predictor.predict(&Tensor::ones(&[1, 2]))?);
    Ok(())
}
