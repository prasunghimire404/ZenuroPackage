use crate::traits::{check_2d, check_xy, Classifier, Regressor};
use std::collections::HashMap;
use zenuro_core::{Error, Result};
use zenuro_tensor::Tensor;

fn squared_dist(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| (x - y) * (x - y)).sum()
}

#[derive(Debug, Clone)]
pub struct KNNClassifier {
    pub k: usize,
    x_train: Vec<f64>,
    y_train: Vec<usize>,
    n_samples: usize,
    n_features: usize,
    fitted: bool,
}

impl KNNClassifier {
    pub fn new(k: usize) -> Result<Self> {
        if k == 0 {
            return Err(Error::InvalidConfig("KNN k must be > 0".into()));
        }
        Ok(Self {
            k,
            x_train: Vec::new(),
            y_train: Vec::new(),
            n_samples: 0,
            n_features: 0,
            fitted: false,
        })
    }
}

impl Classifier for KNNClassifier {
    fn fit(&mut self, x: &Tensor, y: &Tensor) -> Result<()> {
        let (n, d) = check_xy(x, y)?;
        if self.k > n {
            return Err(Error::InvalidConfig(
                "KNN k cannot exceed number of training samples".into(),
            ));
        }
        self.x_train = x.to_vec();
        self.y_train = y.as_slice().iter().map(|&v| v as usize).collect();
        self.n_samples = n;
        self.n_features = d;
        self.fitted = true;
        Ok(())
    }

    fn predict(&self, x: &Tensor) -> Result<Vec<usize>> {
        if !self.fitted {
            return Err(Error::InvalidConfig("KNNClassifier is not fitted".into()));
        }
        let (n, d) = check_2d(x)?;
        if d != self.n_features {
            return Err(Error::ShapeMismatch {
                expected: vec![n, self.n_features],
                got: vec![n, d],
            });
        }
        let x_data = x.as_slice();
        let mut preds = Vec::with_capacity(n);

        for r in 0..n {
            let query = &x_data[r * d..(r + 1) * d];
            let mut dists: Vec<(f64, usize)> = (0..self.n_samples)
                .map(|i| {
                    let train_row = &self.x_train[i * d..(i + 1) * d];
                    (squared_dist(query, train_row), self.y_train[i])
                })
                .collect();
            dists.sort_by(|a, b| a.0.total_cmp(&b.0));

            let mut counts: HashMap<usize, usize> = HashMap::new();
            for &(_, cls) in dists.iter().take(self.k) {
                *counts.entry(cls).or_insert(0) += 1;
            }
            let best = counts
                .into_iter()
                .max_by(|a, b| a.1.cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
                .map(|(cls, _)| cls)
                .unwrap();
            preds.push(best);
        }

        Ok(preds)
    }
}

#[derive(Debug, Clone)]
pub struct KNNRegressor {
    pub k: usize,
    x_train: Vec<f64>,
    y_train: Vec<f64>,
    n_samples: usize,
    n_features: usize,
    fitted: bool,
}

impl KNNRegressor {
    pub fn new(k: usize) -> Result<Self> {
        if k == 0 {
            return Err(Error::InvalidConfig("KNN k must be > 0".into()));
        }
        Ok(Self {
            k,
            x_train: Vec::new(),
            y_train: Vec::new(),
            n_samples: 0,
            n_features: 0,
            fitted: false,
        })
    }
}

impl Regressor for KNNRegressor {
    fn fit(&mut self, x: &Tensor, y: &Tensor) -> Result<()> {
        let (n, d) = check_xy(x, y)?;
        if self.k > n {
            return Err(Error::InvalidConfig(
                "KNN k cannot exceed number of training samples".into(),
            ));
        }
        self.x_train = x.to_vec();
        self.y_train = y.to_vec();
        self.n_samples = n;
        self.n_features = d;
        self.fitted = true;
        Ok(())
    }

    fn predict(&self, x: &Tensor) -> Result<Tensor> {
        if !self.fitted {
            return Err(Error::InvalidConfig("KNNRegressor is not fitted".into()));
        }
        let (n, d) = check_2d(x)?;
        if d != self.n_features {
            return Err(Error::ShapeMismatch {
                expected: vec![n, self.n_features],
                got: vec![n, d],
            });
        }
        let x_data = x.as_slice();
        let mut out = Vec::with_capacity(n);

        for r in 0..n {
            let query = &x_data[r * d..(r + 1) * d];
            let mut dists: Vec<(f64, f64)> = (0..self.n_samples)
                .map(|i| {
                    let train_row = &self.x_train[i * d..(i + 1) * d];
                    (squared_dist(query, train_row), self.y_train[i])
                })
                .collect();
            dists.sort_by(|a, b| a.0.total_cmp(&b.0));

            let mean_y: f64 =
                dists.iter().take(self.k).map(|&(_, y)| y).sum::<f64>() / (self.k as f64);
            out.push(mean_y);
        }

        Tensor::from_vec(out, &[n, 1])?.on(x.device())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use zenuro_core::Device;

    #[test]
    fn knn_classifier_and_regressor() {
        let x = Tensor::from_vec(vec![0.0, 0.0, 0.1, 0.1, 5.0, 5.0, 5.1, 5.1], &[4, 2])
            .unwrap()
            .on(Device::Cpu)
            .unwrap();
        let y_cls = Tensor::from_vec(vec![0.0, 0.0, 1.0, 1.0], &[4, 1])
            .unwrap()
            .on(Device::Cpu)
            .unwrap();

        let mut clf = KNNClassifier::new(3).unwrap();
        clf.fit(&x, &y_cls).unwrap();
        assert_eq!(clf.predict(&x).unwrap(), vec![0, 0, 1, 1]);

        let y_reg = Tensor::from_vec(vec![1.0, 1.0, 9.0, 9.0], &[4, 1])
            .unwrap()
            .on(Device::Cpu)
            .unwrap();
        let mut reg = KNNRegressor::new(2).unwrap();
        reg.fit(&x, &y_reg).unwrap();
        let preds = reg.predict(&x).unwrap();
        assert_eq!(preds.as_slice(), &[1.0, 1.0, 9.0, 9.0]);
    }
}
