use zenuro::prelude::*;

fn main() -> Result<()> {
    let w = Var::param(Tensor::from_slice(&[3.0], &[1])?);
    let loss = w.mul(&w)?.sum_all();
    loss.backward()?;
    println!("gradient: {}", w.grad().unwrap());
    Ok(())
}
