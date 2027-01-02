use zenuro_core::Device;
use zenuro_quant::quantize_int8;
use zenuro_tensor::Tensor;

fn main() -> zenuro_core::Result<()> {
    let weights = Tensor::from_slice(&[-1.0, 0.25, 0.5, 1.0], &[4])?;
    let quantized = quantize_int8(&weights)?;
    println!("int8: {:?}", quantized.data);
    println!("restored: {}", quantized.dequantize(Device::Cpu)?);
    Ok(())
}
