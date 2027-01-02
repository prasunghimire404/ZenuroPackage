use zenuro_autograd::Var;
use zenuro_optim::{Optimizer, SGD};
use zenuro_tensor::Tensor;

fn main() -> zenuro_core::Result<()> {
    let w = Var::param(Tensor::from_slice(&[5.0], &[1])?);
    let mut optimizer = SGD::new(vec![w.clone()], 0.1);
    for _ in 0..20 {
        optimizer.zero_grad();
        w.mul(&w)?.sum_all().backward()?;
        optimizer.step()?;
    }
    println!("w: {}", w.data());
    Ok(())
}
