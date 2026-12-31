use zenuro_core::{Error, Result};
use zenuro_metrics::{accuracy, r2_score};
use zenuro_tensor::Tensor;

pub trait Regressor {
    fn fit(&mut self, x: &Tensor, y: &Tensor) -> Result<()>;
    fn predict(&self, x: &Tensor) -> Result<Tensor>;

    fn score(&self, x: &Tensor, y: &Tensor) -> Result<f64> {
        let preds = self.predict(x)?;
        r2_score(y.as_slice(), preds.as_slice())
    }
}

pub trait Classifier {
    fn fit(&mut self, x: &Tensor, y: &Tensor) -> Result<()>;
    fn predict(&self, x: &Tensor) -> Result<Vec<usize>>;

    fn score(&self, x: &Tensor, y: &Tensor) -> Result<f64> {
        let preds = self.predict(x)?;
        let y_true: Vec<usize> = y.as_slice().iter().map(|&v| v as usize).collect();
        accuracy(&y_true, &preds)
    }
}

pub trait Clusterer {
    fn fit(&mut self, x: &Tensor) -> Result<()>;
    fn predict(&self, x: &Tensor) -> Result<Vec<usize>>;

    fn fit_predict(&mut self, x: &Tensor) -> Result<Vec<usize>> {
        self.fit(x)?;
        self.predict(x)
    }
}

pub(crate) fn check_2d(x: &Tensor) -> Result<(usize, usize)> {
    if x.ndim() != 2 {
        return Err(Error::ShapeMismatch {
            expected: vec![0, 0],
            got: x.shape().to_vec(),
        });
    }
    let (rows, cols) = (x.shape()[0], x.shape()[1]);
    if rows == 0 || cols == 0 {
        return Err(Error::EmptyTensor);
    }
    Ok((rows, cols))
}

pub(crate) fn check_xy(x: &Tensor, y: &Tensor) -> Result<(usize, usize)> {
    let (rows, cols) = check_2d(x)?;
    if y.is_empty() {
        return Err(Error::EmptyTensor);
    }
    if y.numel() != rows {
        return Err(Error::ShapeMismatch {
            expected: vec![rows],
            got: vec![y.numel()],
        });
    }
    Ok((rows, cols))
}
