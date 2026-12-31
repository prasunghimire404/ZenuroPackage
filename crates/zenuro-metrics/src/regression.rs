use zenuro_core::{Error, Result};

fn check_same_non_empty(y_true: &[f64], y_pred: &[f64]) -> Result<usize> {
    if y_true.is_empty() {
        return Err(Error::EmptyTensor);
    }
    if y_true.len() != y_pred.len() {
        return Err(Error::ShapeMismatch {
            expected: vec![y_true.len()],
            got: vec![y_pred.len()],
        });
    }
    Ok(y_true.len())
}

pub fn mae(y_true: &[f64], y_pred: &[f64]) -> Result<f64> {
    let n = check_same_non_empty(y_true, y_pred)?;
    let sum: f64 = y_true
        .iter()
        .zip(y_pred.iter())
        .map(|(&t, &p)| (t - p).abs())
        .sum();
    Ok(sum / (n as f64))
}

pub fn mse(y_true: &[f64], y_pred: &[f64]) -> Result<f64> {
    let n = check_same_non_empty(y_true, y_pred)?;
    let sum: f64 = y_true
        .iter()
        .zip(y_pred.iter())
        .map(|(&t, &p)| {
            let d = t - p;
            d * d
        })
        .sum();
    Ok(sum / (n as f64))
}

pub fn rmse(y_true: &[f64], y_pred: &[f64]) -> Result<f64> {
    Ok(mse(y_true, y_pred)?.sqrt())
}

pub fn r2_score(y_true: &[f64], y_pred: &[f64]) -> Result<f64> {
    let n = check_same_non_empty(y_true, y_pred)?;
    let mean_t = y_true.iter().sum::<f64>() / (n as f64);
    let ss_res: f64 = y_true
        .iter()
        .zip(y_pred.iter())
        .map(|(&t, &p)| {
            let d = t - p;
            d * d
        })
        .sum();
    let ss_tot: f64 = y_true
        .iter()
        .map(|&t| {
            let d = t - mean_t;
            d * d
        })
        .sum();

    if ss_tot == 0.0 {
        return if ss_res == 0.0 { Ok(1.0) } else { Ok(0.0) };
    }
    Ok(1.0 - ss_res / ss_tot)
}

#[cfg(test)]
mod tests {
    use super::*;
    use zenuro_core::Tolerance;

    #[test]
    fn regression_metrics_match_hand_computed() {
        let y_true = [3.0, -0.5, 2.0, 7.0];
        let y_pred = [2.5, 0.0, 2.0, 8.0];
        let tol = Tolerance::F64_DEFAULT;

        // |errs| = [0.5, 0.5, 0.0, 1.0] -> MAE = 0.5
        // sq_errs = [0.25, 0.25, 0.0, 1.0] -> MSE = 0.375, RMSE = sqrt(0.375)
        assert!(tol.is_close(mae(&y_true, &y_pred).unwrap(), 0.5));
        assert!(tol.is_close(mse(&y_true, &y_pred).unwrap(), 0.375));
        assert!(tol.is_close(rmse(&y_true, &y_pred).unwrap(), 0.375_f64.sqrt()));

        // mean_y = 2.875, ss_tot = 29.1875, ss_res = 1.5 -> R2 = 1 - 1.5/29.1875
        let expected_r2 = 1.0 - 1.5 / 29.1875;
        assert!(tol.is_close(r2_score(&y_true, &y_pred).unwrap(), expected_r2));
    }
}
