use zenuro::prelude::*;

fn main() -> Result<()> {
    let mut x_vals = Vec::new();
    let mut y_vals = Vec::new();
    for i in 0..40 {
        let x0 = ((i as f64) - 20.0) * 0.1;
        let x1 = (((i * 7) % 13) as f64 - 6.0) * 0.15;
        x_vals.push(x0);
        x_vals.push(x1);
        y_vals.push(3.0 * x0 - 2.0 * x1 + 0.5);
    }

    let x = Tensor::from_vec(x_vals, &[40, 2])?;
    let y = Tensor::from_vec(y_vals, &[40, 1])?;

    let mut model = Linear::with_seed(2, 1, 7)?;
    let history = Trainer::adam(&mut model, 0.1, Loss::Mse)
        .epochs(300)
        .batch_size(16)
        .log_every(100)
        .fit(&x, &y)?;

    println!("Final MSE: {:.8}", history.train_losses.last().unwrap());
    println!("Learned weights: {}", model.weight.data());
    println!("Learned bias:    {}", model.bias.as_ref().unwrap().data());
    Ok(())
}
