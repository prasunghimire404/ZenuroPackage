use zenuro::prelude::*;

fn main() -> Result<()> {
    let mut x_vals = Vec::new();
    let mut y_vals = Vec::new();
    for i in 0..40 {
        let x0 = ((i as f64) - 20.0) * 0.2;
        let x1 = if i < 20 { -1.0 } else { 1.0 };
        x_vals.push(x0);
        x_vals.push(x1);
        y_vals.push(if x0 + x1 > 0.0 { 1.0 } else { 0.0 });
    }

    let x = Tensor::from_vec(x_vals, &[40, 2])?;
    let y = Tensor::from_vec(y_vals, &[40, 1])?;

    let mut model = Sequential::new().add(Linear::with_seed(2, 1, 5)?);
    Trainer::adam(&mut model, 0.1, Loss::BceWithLogits)
        .epochs(200)
        .log_every(50)
        .fit(&x, &y)?;

    let logits = predict(&mut model, &x)?;
    let correct = logits
        .as_slice()
        .iter()
        .zip(y.as_slice().iter())
        .filter(|(&l, &t)| ((l >= 0.0) as i32 as f64 - t).abs() < 1e-6)
        .count();
    println!("Accuracy: {correct}/40");
    Ok(())
}
