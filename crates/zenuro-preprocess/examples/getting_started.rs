use zenuro_core::{Device, Result};
use zenuro_preprocess::{ImputeStrategy, Pipeline, SimpleImputer, StandardScaler, Transformer};
use zenuro_tensor::Tensor;

fn main() -> Result<()> {
    let x =
        Tensor::from_slice(&[1.0, 10.0, f64::NAN, 20.0, 3.0, 30.0], &[3, 2])?.on(Device::Cpu)?;
    let mut pipe = Pipeline::new()
        .add(SimpleImputer::new(ImputeStrategy::Mean))
        .add(StandardScaler::new());

    let scaled = pipe.fit_transform(&x)?;
    let saved_state = pipe.to_json()?;
    let restored = Pipeline::from_json(&saved_state)?;
    assert_eq!(restored.transform(&x)?.shape(), scaled.shape());
    Ok(())
}
