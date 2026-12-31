use crate::traits::{check_xy, Classifier, Regressor};
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use zenuro_core::{Error, Result};
use zenuro_tensor::Tensor;

fn build_folds(n: usize, k: usize, seed: Option<u64>) -> Result<Vec<Vec<usize>>> {
    if k < 2 || k > n {
        return Err(Error::InvalidConfig(format!(
            "k_fold_cv requires 2 <= k <= n (got k={k}, n={n})"
        )));
    }
    let mut idx: Vec<usize> = (0..n).collect();
    if let Some(s) = seed {
        let mut rng = StdRng::seed_from_u64(s);
        idx.shuffle(&mut rng);
    }
    let mut folds = vec![Vec::new(); k];
    for (pos, sample_idx) in idx.into_iter().enumerate() {
        folds[pos % k].push(sample_idx);
    }
    Ok(folds)
}

pub fn k_fold_cv_classifier<C, F>(
    x: &Tensor,
    y: &Tensor,
    k: usize,
    seed: Option<u64>,
    mut make_model: F,
) -> Result<Vec<f64>>
where
    C: Classifier,
    F: FnMut() -> C,
{
    let (n, _) = check_xy(x, y)?;
    let folds = build_folds(n, k, seed)?;
    let mut scores = Vec::with_capacity(k);

    for val_fold in 0..k {
        let val_idx = &folds[val_fold];
        let mut train_idx = Vec::new();
        for (f, fold) in folds.iter().enumerate() {
            if f != val_fold {
                train_idx.extend_from_slice(fold);
            }
        }
        let x_tr = x.index_select(0, &train_idx)?;
        let y_tr = y.index_select(0, &train_idx)?;
        let x_va = x.index_select(0, val_idx)?;
        let y_va = y.index_select(0, val_idx)?;

        let mut model = make_model();
        model.fit(&x_tr, &y_tr)?;
        scores.push(model.score(&x_va, &y_va)?);
    }
    Ok(scores)
}

pub fn k_fold_cv_regressor<R, F>(
    x: &Tensor,
    y: &Tensor,
    k: usize,
    seed: Option<u64>,
    mut make_model: F,
) -> Result<Vec<f64>>
where
    R: Regressor,
    F: FnMut() -> R,
{
    let (n, _) = check_xy(x, y)?;
    let folds = build_folds(n, k, seed)?;
    let mut scores = Vec::with_capacity(k);

    for val_fold in 0..k {
        let val_idx = &folds[val_fold];
        let mut train_idx = Vec::new();
        for (f, fold) in folds.iter().enumerate() {
            if f != val_fold {
                train_idx.extend_from_slice(fold);
            }
        }
        let x_tr = x.index_select(0, &train_idx)?;
        let y_tr = y.index_select(0, &train_idx)?;
        let x_va = x.index_select(0, val_idx)?;
        let y_va = y.index_select(0, val_idx)?;

        let mut model = make_model();
        model.fit(&x_tr, &y_tr)?;
        scores.push(model.score(&x_va, &y_va)?);
    }
    Ok(scores)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{GaussianNB, LinearRegression};
    use zenuro_core::Device;

    #[test]
    fn k_fold_cv_runs_for_classifier_and_regressor() {
        let x = Tensor::from_vec(
            vec![
                -3.0, -3.0, -2.8, -2.2, -2.5, -2.0, -2.2, -2.7, -2.0, -2.5, -2.6, -2.1, 2.0, 2.0,
                2.5, 3.0, 3.0, 2.5, 2.2, 2.8, 2.7, 2.1, 2.9, 2.4,
            ],
            &[12, 2],
        )
        .unwrap()
        .on(Device::Cpu)
        .unwrap();
        let y_cls = Tensor::from_vec(
            vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            &[12, 1],
        )
        .unwrap()
        .on(Device::Cpu)
        .unwrap();

        let scores = k_fold_cv_classifier(&x, &y_cls, 3, Some(42), GaussianNB::new).unwrap();
        assert_eq!(scores.len(), 3);
        assert!(scores.iter().all(|&s| s == 1.0));

        let y_reg = Tensor::from_vec(
            vec![
                -6.0, -5.0, -4.5, -4.9, -4.5, -4.7, 4.0, 5.5, 5.5, 5.0, 4.8, 5.3,
            ],
            &[12, 1],
        )
        .unwrap()
        .on(Device::Cpu)
        .unwrap();
        let reg_scores =
            k_fold_cv_regressor(&x, &y_reg, 3, Some(42), LinearRegression::default).unwrap();
        assert_eq!(reg_scores.len(), 3);
        assert!(reg_scores.iter().all(|&s| s > 0.99));
    }
}
