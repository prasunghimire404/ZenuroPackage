use zenuro_autograd::Var;
use zenuro_core::{Device, Result};
use zenuro_loss::cross_entropy_loss;
use zenuro_tensor::Tensor;

fn main() -> Result<()> {
    let logits = Var::new(
        Tensor::from_slice(&[1.0, 2.5, 0.2, -0.5, 0.3, 1.8], &[2, 3])?.on(Device::Cpu)?,
        true,
    );
    let loss = cross_entropy_loss(&logits, &[1, 2])?;
    loss.backward()?;
    Ok(())
}
