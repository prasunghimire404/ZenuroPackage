use zenuro::prelude::*;

fn main() -> Result<()> {
    let weights = Tensor::from_slice(&[-1.0, 0.25, 0.5, 1.0], &[4])?;
    let quantized = quantize_int8(&weights)?;
    println!("int8: {:?}", quantized.data);
    println!("restored: {}", quantized.dequantize(Device::Cpu)?);
    Ok(())
}
