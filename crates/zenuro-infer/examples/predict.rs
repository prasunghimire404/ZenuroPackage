use zenuro_core::Device;
use zenuro_infer::Predictor;
use zenuro_nn::{Linear, Module};
use zenuro_tensor::Tensor;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut model = Linear::with_seed(2, 1, 7)?;
    model.to(Device::Cpu)?;
    let predictor = Predictor::new(model, None);
    let input = Tensor::from_slice(&[1.0, 2.0, 3.0, 4.0], &[2, 2])?;
    let output = predictor.predict(&input)?;
    println!("predictions: {output}");
    Ok(())
}
