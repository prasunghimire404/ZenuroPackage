use zenuro_core::{Device, Result, Tolerance};

fn main() -> Result<()> {
    println!("device: {}", Device::gpu(0));
    println!("close: {}", Tolerance::F64_DEFAULT.is_close(0.1 + 0.2, 0.3));
    Ok(())
}
