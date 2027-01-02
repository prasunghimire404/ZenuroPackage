use zenuro_nn::{Linear, Sequential};
use zenuro_tensor::Tensor;
use zenuro_train::{predict, Loss, Trainer};

fn main() -> zenuro_core::Result<()> {
    let x = Tensor::from_slice(&[0.0, 1.0, 2.0, 3.0], &[4, 1])?;
    let y = Tensor::from_slice(&[1.0, 3.0, 5.0, 7.0], &[4, 1])?;
    let mut model = Sequential::new().add(Linear::with_seed(1, 1, 7)?);
    Trainer::adam(&mut model, 0.1, Loss::Mse).epochs(300).fit(&x, &y)?;
    println!("{}", predict(&mut model, &x)?);
    Ok(())
}
