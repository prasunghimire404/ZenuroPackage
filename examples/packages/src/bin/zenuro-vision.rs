use zenuro_autograd::Var;
use zenuro_nn::Module;
use zenuro_tensor::Tensor;
use zenuro_vision::MaxPool2d;

fn main() -> zenuro_core::Result<()> {
    let image = Var::from_tensor(Tensor::ones(&[1, 1, 4, 4]));
    let pooled = MaxPool2d::new(2, 2)?.forward(&image)?;
    println!("pooled shape: {:?}", pooled.shape());
    Ok(())
}
