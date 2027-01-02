use zenuro::prelude::*;

fn main() -> Result<()> {
    let model = Sequential::new()
        .add(Linear::with_seed(4, 8, 1)?)
        .add(ReLU)
        .add(Linear::with_seed(8, 2, 2)?);
    let output = model.forward(&Var::from_tensor(Tensor::ones(&[3, 4])))?;
    println!("output shape: {:?}", output.shape());
    Ok(())
}
