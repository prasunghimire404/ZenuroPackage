use crate::decoded::Table;
use crate::error::DataResult;
use crate::format::jsonl::JsonlReader;
use crate::limits::Limits;
use crate::source::DataSource;
use crate::transform::table_to_xy;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use zenuro_core::{Error, Result};
use zenuro_tensor::Tensor;

pub trait IterableDataset {
    type Item;
    fn stream(&self) -> DataResult<Box<dyn Iterator<Item = DataResult<Self::Item>>>>;
}

pub struct JsonlIterableDataset {
    source: DataSource,
    limits: Limits,
}

impl JsonlIterableDataset {
    pub fn new(source: DataSource, limits: Limits) -> Self {
        Self { source, limits }
    }
}

impl IterableDataset for JsonlIterableDataset {
    type Item = serde_json::Value;

    fn stream(&self) -> DataResult<Box<dyn Iterator<Item = DataResult<Self::Item>>>> {
        let iter = JsonlReader::new().stream(&self.source, &self.limits)?;
        Ok(Box::new(iter))
    }
}

pub struct TableDataset {
    inner: TensorDataset,
}

impl TableDataset {
    pub fn from_table(
        table: &Table,
        feature_cols: &[usize],
        target_cols: &[usize],
    ) -> DataResult<Self> {
        let (x, y) = table_to_xy(table, feature_cols, target_cols)?;
        let inner = TensorDataset::new(x, y).map_err(|e| crate::error::DataError::Unsupported {
            format: "table",
            feature: e.to_string(),
        })?;
        Ok(Self { inner })
    }
}

impl Dataset for TableDataset {
    fn len(&self) -> usize {
        self.inner.len()
    }

    fn get(&self, index: usize) -> Result<(Tensor, Tensor)> {
        self.inner.get(index)
    }
}

pub trait Dataset {
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    fn get(&self, index: usize) -> Result<(Tensor, Tensor)>;
}

pub struct TensorDataset {
    x: Tensor,
    y: Tensor,
}

impl TensorDataset {
    pub fn new(x: Tensor, y: Tensor) -> Result<Self> {
        if x.ndim() == 0 || y.ndim() == 0 {
            return Err(Error::ShapeMismatch {
                expected: vec![1, 1],
                got: x.shape().to_vec(),
            });
        }
        if x.shape()[0] != y.shape()[0] {
            return Err(Error::ShapeMismatch {
                expected: vec![x.shape()[0]],
                got: vec![y.shape()[0]],
            });
        }
        Ok(Self { x, y })
    }
}

impl Dataset for TensorDataset {
    fn len(&self) -> usize {
        self.x.shape()[0]
    }

    fn get(&self, index: usize) -> Result<(Tensor, Tensor)> {
        if index >= self.len() {
            return Err(Error::OutOfBounds {
                index,
                len: self.len(),
            });
        }
        Ok((self.x.select(0, index)?, self.y.select(0, index)?))
    }
}

pub struct DataLoader<'a, D: Dataset> {
    dataset: &'a D,
    batch_size: usize,
    shuffle: bool,
    seed: u64,
}

impl<'a, D: Dataset> DataLoader<'a, D> {
    pub fn new(dataset: &'a D, batch_size: usize) -> Self {
        Self {
            dataset,
            batch_size: batch_size.max(1),
            shuffle: false,
            seed: 42,
        }
    }

    pub fn shuffle(mut self, shuffle: bool) -> Self {
        self.shuffle = shuffle;
        self
    }

    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    pub fn iter(&self) -> DataLoaderIter<'a, D> {
        let mut indices: Vec<usize> = (0..self.dataset.len()).collect();
        if self.shuffle {
            let mut rng = StdRng::seed_from_u64(self.seed);
            indices.shuffle(&mut rng);
        }
        DataLoaderIter {
            dataset: self.dataset,
            indices,
            batch_size: self.batch_size,
            pos: 0,
        }
    }
}

pub struct DataLoaderIter<'a, D: Dataset> {
    dataset: &'a D,
    indices: Vec<usize>,
    batch_size: usize,
    pos: usize,
}

impl<D: Dataset> Iterator for DataLoaderIter<'_, D> {
    type Item = Result<(Tensor, Tensor)>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.pos >= self.indices.len() {
            return None;
        }
        let end = (self.pos + self.batch_size).min(self.indices.len());
        let batch_idx = &self.indices[self.pos..end];
        self.pos = end;

        let mut xs = Vec::with_capacity(batch_idx.len());
        let mut ys = Vec::with_capacity(batch_idx.len());
        for &idx in batch_idx {
            match self.dataset.get(idx) {
                Ok((x, y)) => {
                    xs.push(x);
                    ys.push(y);
                }
                Err(e) => return Some(Err(e)),
            }
        }
        let x_refs: Vec<&Tensor> = xs.iter().collect();
        let y_refs: Vec<&Tensor> = ys.iter().collect();
        match (Tensor::stack(&x_refs, 0), Tensor::stack(&y_refs, 0)) {
            (Ok(xb), Ok(yb)) => Some(Ok((xb, yb))),
            (Err(e), _) | (_, Err(e)) => Some(Err(e)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use zenuro_core::Device;

    #[test]
    fn dataloader_batches_and_shuffles_deterministically() {
        let x = Tensor::arange(0.0, 10.0, 1.0)
            .unwrap()
            .reshape(&[5, 2])
            .unwrap()
            .on(Device::Cpu)
            .unwrap();
        let y = Tensor::arange(0.0, 5.0, 1.0)
            .unwrap()
            .reshape(&[5, 1])
            .unwrap()
            .on(Device::Cpu)
            .unwrap();

        let ds = TensorDataset::new(x, y).unwrap();
        let loader1 = DataLoader::new(&ds, 2).shuffle(true).seed(99);
        let loader2 = DataLoader::new(&ds, 2).shuffle(true).seed(99);

        let b1: Vec<(Tensor, Tensor)> = loader1.iter().map(Result::unwrap).collect();
        let b2: Vec<(Tensor, Tensor)> = loader2.iter().map(Result::unwrap).collect();
        assert_eq!(b1.len(), 3);
        assert_eq!(b1[0].0.shape(), &[2, 2]);
        assert_eq!(b1[2].0.shape(), &[1, 2]);
        assert_eq!(b1[0].0.as_slice(), b2[0].0.as_slice());
    }
}
