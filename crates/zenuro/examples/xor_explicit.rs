use zenuro_core::Result;
use zenuro_nn::{Linear, Sequential, Sigmoid, Tanh};
use zenuro_tensor::Tensor;
use zenuro_train::{predict, Loss, Trainer};

fn main() -> Result<()> {
    let x = Tensor::from_slice(&[0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0], &[4, 2])?;
    let y = Tensor::from_slice(&[0.0, 1.0, 1.0, 0.0], &[4, 1])?;

    let mut model = Sequential::new()
        .add(Linear::with_seed(2, 8, 101)?)
        .add(Tanh)
        .add(Linear::with_seed(8, 1, 102)?)
        .add(Sigmoid);

    let history = Trainer::adam(&mut model, 0.05, Loss::Mse)
        .epochs(400)
        .seed(42)
        .fit(&x, &y)?;

    println!("Final loss: {:.6}", history.train_losses.last().unwrap());
    println!("Predictions:\n{}", predict(&mut model, &x)?);
    Ok(())
}
