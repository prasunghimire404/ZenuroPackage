use zenuro::prelude::*;

fn main() -> Result<()> {
    let image = Var::from_tensor(Tensor::ones(&[1, 1, 4, 4]));
    let pooled = MaxPool2d::new(2, 2)?.forward(&image)?;
    println!("pooled shape: {:?}", pooled.shape());
    Ok(())
}
