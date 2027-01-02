use zenuro_autograd::Var;
use zenuro_nn::{Linear, Module, ReLU, Sequential};
use zenuro_tensor::Tensor;

fn main() -> zenuro_core::Result<()> {
    let model = Sequential::new()
        .add(Linear::with_seed(4, 8, 1)?)
        .add(ReLU)
        .add(Linear::with_seed(8, 2, 2)?);
    let output = model.forward(&Var::from_tensor(Tensor::ones(&[3, 4])))?;
    println!("output shape: {:?}", output.shape());
    Ok(())
}
