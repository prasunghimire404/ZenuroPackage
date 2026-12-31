use zenuro_core::{Device, Result};
use zenuro_nn::Module;
use zenuro_tensor::Tensor;
use zenuro_vision::{Conv2d, Flatten};

fn main() -> Result<()> {
    let image = Tensor::ones(&[1, 1, 5, 5]).to_device(Device::Cpu)?;
    let conv = Conv2d::with_seed(1, 2, 3, 1, 0, 42)?;
    let features = conv.forward(&zenuro_autograd::Var::from_tensor(image))?;
    println!("convolution output shape: {:?}", features.shape());
    let flattened = Flatten.forward(&features)?;
    println!("flattened shape: {:?}", flattened.shape());
    Ok(())
}
