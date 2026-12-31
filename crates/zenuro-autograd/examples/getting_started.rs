use zenuro_autograd::Var;
use zenuro_core::{Device, Result};
use zenuro_tensor::Tensor;

fn main() -> Result<()> {
    let x = Var::new(Tensor::from_slice(&[2.0], &[1])?.on(Device::Cpu)?, true);
    let w = Var::param(Tensor::from_slice(&[-3.0], &[1])?.on(Device::Cpu)?);
    let b = Var::param(Tensor::from_slice(&[1.0], &[1])?.on(Device::Cpu)?);

    let y = (&x.mul(&w)? + &b)?;
    let loss = y.mul(&y)?;
    loss.backward()?;

    println!("dL/dw = {:?}", w.grad().unwrap().item()?); // -20.0
    println!("dL/db = {:?}", b.grad().unwrap().item()?); // -10.0
    Ok(())
}
