use zenuro::prelude::*;

fn main() -> Result<()> {
    let sum = CpuBackend::new().add(&[1.0, 2.0], &[3.0, 4.0])?;
    println!("{sum:?}");
    Ok(())
}
