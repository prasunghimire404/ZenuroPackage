use zenuro::prelude::*;

fn main() -> Result<()> {
    let a = Tensor::from_slice(&[1.0, 2.0, 3.0, 4.0], &[2, 2])?;
    let b = Tensor::eye(2);
    println!("{}", a.matmul(&b)?);
    Ok(())
}
