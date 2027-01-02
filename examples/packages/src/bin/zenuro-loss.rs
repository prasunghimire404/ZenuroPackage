use zenuro_autograd::Var;
use zenuro_loss::mse_loss;
use zenuro_tensor::Tensor;

fn main() -> zenuro_core::Result<()> {
    let prediction = Var::param(Tensor::from_slice(&[2.0, 4.0], &[2])?);
    let target = Var::from_tensor(Tensor::from_slice(&[1.0, 2.0], &[2])?);
    let loss = mse_loss(&prediction, &target)?;
    println!("loss: {}", loss.data());
    Ok(())
}
