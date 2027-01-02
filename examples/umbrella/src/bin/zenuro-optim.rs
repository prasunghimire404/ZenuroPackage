use zenuro::prelude::*;

fn main() -> Result<()> {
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
