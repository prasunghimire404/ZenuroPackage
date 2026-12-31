use zenuro_core::{Error, Result};
use zenuro_tensor::Tensor;

pub trait Transformer {
    fn fit(&mut self, x: &Tensor) -> Result<()>;
    fn transform(&self, x: &Tensor) -> Result<Tensor>;

    fn fit_transform(&mut self, x: &Tensor) -> Result<Tensor> {
        self.fit(x)?;
        self.transform(x)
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
