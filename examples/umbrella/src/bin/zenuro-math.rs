use zenuro::prelude::*;
use zenuro::math::{Matrix, Vector};

fn main() -> Result<()> {
    let a = Matrix::from_slice(&[4.0, 7.0, 2.0, 6.0], 2, 2)?;
    let b = Vector::from_slice(&[1.0, 2.0]);
    println!("x = {:?}", a.solve(&b)?.as_slice());
    Ok(())
}
