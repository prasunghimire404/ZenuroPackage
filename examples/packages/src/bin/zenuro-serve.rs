use std::net::SocketAddr;
use zenuro_infer::Predictor;
use zenuro_io::CheckpointMetadata;
use zenuro_nn::{Linear, Sequential};
use zenuro_serve::{serve, AppState};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = Sequential::new().add(Linear::with_seed(2, 1, 1)?);
    let metadata = CheckpointMetadata::new("linear", 1, serde_json::json!({}));
    let state = AppState::from_predictor(Predictor::new(model, Some(metadata)), "linear", 2, 8);
    let address: SocketAddr = "127.0.0.1:8080".parse()?;
    println!("listening on http://{address}, press Ctrl+C to stop");
    serve(address, state).await?;
    Ok(())
}
