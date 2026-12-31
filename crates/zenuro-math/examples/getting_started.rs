use zenuro_core::{Result, Tolerance};
use zenuro_math::{Matrix, Vector};

fn main() -> Result<()> {
    let a = Matrix::from_slice(&[4.0, 7.0, 2.0, 6.0], 2, 2)?;
    let b = Vector::from_slice(&[1.0, 2.0]);

    let x = a.solve(&b)?;
    let inv = a.inverse()?;
    let prod = a.matmul(&inv)?;

    assert!(Tolerance::F64_DEFAULT.is_close(prod.get(0, 0)?, 1.0));
    assert!(Tolerance::F64_DEFAULT.is_close(x.get(0)?, -0.8));
    Ok(())
}
