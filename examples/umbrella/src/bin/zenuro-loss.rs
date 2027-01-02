use zenuro::prelude::*;

fn main() -> Result<()> {
    let prediction = Var::param(Tensor::from_slice(&[2.0, 4.0], &[2])?);
    let target = Var::from_tensor(Tensor::from_slice(&[1.0, 2.0], &[2])?);
    let loss = mse_loss(&prediction, &target)?;
    println!("loss: {}", loss.data());
    Ok(())
}
