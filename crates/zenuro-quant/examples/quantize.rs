use zenuro_core::{Device, Result};
use zenuro_quant::quantize_int8;
use zenuro_tensor::Tensor;

fn main() -> Result<()> {
    let weights = Tensor::from_vec(vec![-1.0, -0.25, 0.5, 1.0], &[2, 2])?;
    let quantized = quantize_int8(&weights)?;
    let restored = quantized.dequantize(Device::Cpu)?;
    println!(
        "packed bytes={}, restored={restored}",
        quantized.int8_bytes()
    );
    Ok(())
}
