use zenuro::prelude::*;

fn main() -> Result<()> {
    let x = Tensor::from_slice(&[10.0, 20.0, 30.0], &[3, 1])?;
    println!("{}", StandardScaler::new().fit_transform(&x)?);
    Ok(())
}
