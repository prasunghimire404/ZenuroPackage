use zenuro_classic::{Classifier, KNNClassifier};
use zenuro_tensor::Tensor;

fn main() -> zenuro_core::Result<()> {
    let x = Tensor::from_slice(&[1.0, 2.0, 8.0, 9.0], &[4, 1])?;
    let y = Tensor::from_slice(&[0.0, 0.0, 1.0, 1.0], &[4, 1])?;
    let mut model = KNNClassifier::new(1)?;
    model.fit(&x, &y)?;
    println!("{:?}", model.predict(&x)?);
    Ok(())
}
