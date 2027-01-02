use zenuro_autograd::Var;
use zenuro_tensor::Tensor;

fn main() -> zenuro_core::Result<()> {
    let w = Var::param(Tensor::from_slice(&[3.0], &[1])?);
    let loss = w.mul(&w)?.sum_all();
    loss.backward()?;
    println!("gradient: {}", w.grad().unwrap());
    Ok(())
}
