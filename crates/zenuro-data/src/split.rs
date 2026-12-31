use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use zenuro_core::{Error, Result};
use zenuro_tensor::Tensor;

pub struct SplitData {
    pub x_train: Tensor,
    pub y_train: Tensor,
    pub x_val: Tensor,
    pub y_val: Tensor,
    pub x_test: Tensor,
    pub y_test: Tensor,
}

fn validate_xy(x: &Tensor, y: &Tensor) -> Result<usize> {
    if x.ndim() == 0 || y.ndim() == 0 {
        return Err(Error::ShapeMismatch {
            expected: vec![1, 1],
            got: x.shape().to_vec(),
        });
    }
    let n = x.shape()[0];
    if y.shape()[0] != n {
        return Err(Error::ShapeMismatch {
            expected: vec![n],
            got: vec![y.shape()[0]],
        });
    }
    if n < 2 {
        return Err(Error::InvalidConfig(
            "split requires at least 2 samples".into(),
        ));
    }
    Ok(n)
}

pub fn train_test_split(
    x: &Tensor,
    y: &Tensor,
    test_ratio: f64,
    seed: Option<u64>,
) -> Result<(Tensor, Tensor, Tensor, Tensor)> {
    if !(0.0 < test_ratio && test_ratio < 1.0) {
        return Err(Error::InvalidConfig(
            "test_ratio must be in (0.0, 1.0)".into(),
        ));
    }
    let n = validate_xy(x, y)?;
    let test_count = ((n as f64) * test_ratio)
        .round()
        .max(1.0)
        .min((n - 1) as f64) as usize;
    let train_count = n - test_count;

    let mut idx: Vec<usize> = (0..n).collect();
    if let Some(s) = seed {
        let mut rng = StdRng::seed_from_u64(s);
        idx.shuffle(&mut rng);
    }

    let (train_idx, test_idx) = idx.split_at(train_count);
    Ok((
        x.index_select(0, train_idx)?,
        y.index_select(0, train_idx)?,
        x.index_select(0, test_idx)?,
        y.index_select(0, test_idx)?,
    ))
}

pub fn train_val_test_split(
    x: &Tensor,
    y: &Tensor,
    val_ratio: f64,
    test_ratio: f64,
    seed: Option<u64>,
) -> Result<SplitData> {
    if val_ratio <= 0.0 || test_ratio <= 0.0 || val_ratio + test_ratio >= 1.0 {
        return Err(Error::InvalidConfig(
            "val_ratio and test_ratio must be positive and sum < 1.0".into(),
        ));
    }
    let n = validate_xy(x, y)?;
    if n < 3 {
        return Err(Error::InvalidConfig(
            "train_val_test_split requires at least 3 samples".into(),
        ));
    }
    let val_count = ((n as f64) * val_ratio).round().max(1.0) as usize;
    let test_count = ((n as f64) * test_ratio).round().max(1.0) as usize;
    if val_count + test_count >= n {
        return Err(Error::InvalidConfig(
            "dataset too small for requested split ratios".into(),
        ));
    }
    let train_count = n - val_count - test_count;

    let mut idx: Vec<usize> = (0..n).collect();
    if let Some(s) = seed {
        let mut rng = StdRng::seed_from_u64(s);
        idx.shuffle(&mut rng);
    }

    let (train_idx, rest) = idx.split_at(train_count);
    let (val_idx, test_idx) = rest.split_at(val_count);

    Ok(SplitData {
        x_train: x.index_select(0, train_idx)?,
        y_train: y.index_select(0, train_idx)?,
        x_val: x.index_select(0, val_idx)?,
        y_val: y.index_select(0, val_idx)?,
        x_test: x.index_select(0, test_idx)?,
        y_test: y.index_select(0, test_idx)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use zenuro_core::Device;

    #[test]
    fn splits_preserve_total_count() {
        let x = Tensor::ones(&[10, 3]).on(Device::Cpu).unwrap();
        let y = Tensor::zeros(&[10, 1]).on(Device::Cpu).unwrap();

        let (x_tr, y_tr, x_te, y_te) = train_test_split(&x, &y, 0.2, Some(42)).unwrap();
        assert_eq!(x_tr.shape(), &[8, 3]);
        assert_eq!(y_tr.shape(), &[8, 1]);
        assert_eq!(x_te.shape(), &[2, 3]);
        assert_eq!(y_te.shape(), &[2, 1]);

        let s = train_val_test_split(&x, &y, 0.2, 0.2, Some(42)).unwrap();
        assert_eq!(s.x_train.shape(), &[6, 3]);
        assert_eq!(s.x_val.shape(), &[2, 3]);
        assert_eq!(s.x_test.shape(), &[2, 3]);
    }
}
