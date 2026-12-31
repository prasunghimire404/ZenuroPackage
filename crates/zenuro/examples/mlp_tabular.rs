use zenuro::prelude::*;

fn main() -> Result<()> {
    let mut x_vals = Vec::new();
    let mut y_vals = Vec::new();
    for cls in 0..3 {
        let (cx, cy) = match cls {
            0 => (-2.0, -1.5),
            1 => (2.0, -1.5),
            _ => (0.0, 2.0),
        };
        for j in 0..10 {
            x_vals.push(cx + ((j as f64) - 4.5) * 0.08);
            x_vals.push(cy + (((j * 3) % 5) as f64 - 2.0) * 0.08);
            y_vals.push(cls as f64);
        }
    }

    let x = Tensor::from_vec(x_vals, &[30, 2])?;
    let y = Tensor::from_vec(y_vals, &[30, 1])?;

    let mut model = Sequential::new()
        .add(Linear::with_seed(2, 12, 21)?)
        .add(ReLU)
        .add(Linear::with_seed(12, 3, 22)?);

    let history = Trainer::adam(&mut model, 0.05, Loss::CrossEntropy)
        .epochs(200)
        .early_stopping(20, 1e-4)
        .log_every(50)
        .fit_with_val(&x, &y, &x, &y)?;

    let preds = predict(&mut model, &x)?.argmax(1, false)?;
    let correct = preds
        .as_slice()
        .iter()
        .zip(y.as_slice().iter())
        .filter(|(&p, &t)| (p - t).abs() < 1e-6)
        .count();
    println!(
        "Epochs: {}, Val loss: {:.5}, Accuracy: {correct}/30",
        history.epochs_run,
        history.val_losses.last().unwrap()
    );
    Ok(())
}
