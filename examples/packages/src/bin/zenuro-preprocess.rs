use zenuro_preprocess::{StandardScaler, Transformer};
use zenuro_tensor::Tensor;

fn main() -> zenuro_core::Result<()> {
    let x = Tensor::from_slice(&[10.0, 20.0, 30.0], &[3, 1])?;
    println!("{}", StandardScaler::new().fit_transform(&x)?);
    Ok(())
}
