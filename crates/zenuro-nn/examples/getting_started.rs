use zenuro_autograd::Var;
use zenuro_core::{Device, Result};
use zenuro_nn::{Linear, Module, ReLU, Sequential};
use zenuro_tensor::Tensor;

fn main() -> Result<()> {
    let mut model = Sequential::new()
        .add(Linear::with_seed(4, 16, 42)?)
        .add(ReLU)
        .add(Linear::with_seed(16, 2, 43)?);
    model.to(Device::Cpu)?;

    let x = Var::from_tensor(Tensor::ones(&[8, 4]).on(Device::Cpu)?);
    let logits = model.forward(&x)?;
    assert_eq!(logits.shape(), &[8, 2]);
    Ok(())
}
