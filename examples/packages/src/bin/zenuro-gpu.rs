use zenuro_gpu::{Backend, CpuBackend};

fn main() -> zenuro_core::Result<()> {
    let sum = CpuBackend::new().add(&[1.0, 2.0], &[3.0, 4.0])?;
    println!("{sum:?}");
    Ok(())
}
