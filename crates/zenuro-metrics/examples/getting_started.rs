use zenuro_core::Result;
use zenuro_metrics::{accuracy, confusion_matrix, f1_score, r2_score, rmse};

fn main() -> Result<()> {
    let y_true = [1, 0, 1, 1, 0, 0];
    let y_pred = [1, 0, 1, 0, 0, 1];
    println!(
        "acc={:.3}, f1={:.3}",
        accuracy(&y_true, &y_pred)?,
        f1_score(&y_true, &y_pred, 1)?
    );
    println!("cm={:?}", confusion_matrix(&y_true, &y_pred, 2)?);

    let r_true = [3.0, -0.5, 2.0, 7.0];
    let r_pred = [2.5, 0.0, 2.0, 8.0];
    println!(
        "rmse={:.4}, r2={:.4}",
        rmse(&r_true, &r_pred)?,
        r2_score(&r_true, &r_pred)?
    );
    Ok(())
}
