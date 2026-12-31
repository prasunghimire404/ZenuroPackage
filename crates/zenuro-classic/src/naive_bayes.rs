use crate::traits::{check_2d, check_xy, Classifier};
use std::f64::consts::PI;
use zenuro_core::{Error, Result};
use zenuro_tensor::Tensor;

#[derive(Debug, Clone)]
pub struct GaussianNB {
    pub var_smoothing: f64,
    classes: Vec<usize>,
    log_priors: Vec<f64>,
    means: Vec<Vec<f64>>,
    vars: Vec<Vec<f64>>,
    n_features: usize,
    fitted: bool,
}

impl Default for GaussianNB {
    fn default() -> Self {
        Self::new()
    }
}

impl GaussianNB {
    pub fn new() -> Self {
        Self {
            var_smoothing: 1e-9,
            classes: Vec::new(),
            log_priors: Vec::new(),
            means: Vec::new(),
            vars: Vec::new(),
            n_features: 0,
            fitted: false,
        }
    }

    pub fn var_smoothing(mut self, eps: f64) -> Self {
        self.var_smoothing = eps;
        self
    }
}

impl Classifier for GaussianNB {
    fn fit(&mut self, x: &Tensor, y: &Tensor) -> Result<()> {
        let (n, d) = check_xy(x, y)?;
        let y_cls: Vec<usize> = y.as_slice().iter().map(|&v| v as usize).collect();
        let mut classes = y_cls.clone();
        classes.sort_unstable();
        classes.dedup();
        if classes.is_empty() {
            return Err(Error::EmptyTensor);
        }

        let x_data = x.as_slice();
        let mut log_priors = Vec::with_capacity(classes.len());
        let mut means = Vec::with_capacity(classes.len());
        let mut vars = Vec::with_capacity(classes.len());

        for &cls in &classes {
            let rows: Vec<usize> = y_cls
                .iter()
                .enumerate()
                .filter(|&(_, &c)| c == cls)
                .map(|(i, _)| i)
                .collect();
            let count = rows.len() as f64;
            log_priors.push((count / (n as f64)).ln());

            let mut c_mean = vec![0.0; d];
            for &r in &rows {
                for j in 0..d {
                    c_mean[j] += x_data[r * d + j];
                }
            }
            for m in &mut c_mean {
                *m /= count;
            }

            let mut c_var = vec![0.0; d];
            for &r in &rows {
                for j in 0..d {
                    let diff = x_data[r * d + j] - c_mean[j];
                    c_var[j] += diff * diff;
                }
            }
            for v in &mut c_var {
                *v = (*v / count) + self.var_smoothing;
            }

            means.push(c_mean);
            vars.push(c_var);
        }

        self.classes = classes;
        self.log_priors = log_priors;
        self.means = means;
        self.vars = vars;
        self.n_features = d;
        self.fitted = true;
        Ok(())
    }

    fn predict(&self, x: &Tensor) -> Result<Vec<usize>> {
        if !self.fitted {
            return Err(Error::InvalidConfig("GaussianNB is not fitted".into()));
        }
        let (n, d) = check_2d(x)?;
        if d != self.n_features {
            return Err(Error::ShapeMismatch {
                expected: vec![n, self.n_features],
                got: vec![n, d],
            });
        }

        let data = x.as_slice();
        let mut preds = Vec::with_capacity(n);

        for r in 0..n {
            let row = &data[r * d..(r + 1) * d];
            let mut best_cls = self.classes[0];
            let mut best_log_post = f64::NEG_INFINITY;

            for (c_idx, &cls) in self.classes.iter().enumerate() {
                let mut log_post = self.log_priors[c_idx];
                for (j, &val) in row.iter().enumerate() {
                    let v = self.vars[c_idx][j];
                    let diff = val - self.means[c_idx][j];
                    log_post += -0.5 * (2.0 * PI * v).ln() - 0.5 * (diff * diff) / v;
                }
                if log_post > best_log_post {
                    best_log_post = log_post;
                    best_cls = cls;
                }
            }
            preds.push(best_cls);
        }

        Ok(preds)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use zenuro_core::Device;

    #[test]
    fn gaussian_nb_classifies() {
        let x = Tensor::from_vec(vec![-2.0, -2.0, -1.5, -2.5, 2.0, 2.0, 2.5, 1.5], &[4, 2])
            .unwrap()
            .on(Device::Cpu)
            .unwrap();
        let y = Tensor::from_vec(vec![0.0, 0.0, 1.0, 1.0], &[4, 1])
            .unwrap()
            .on(Device::Cpu)
            .unwrap();

        let mut nb = GaussianNB::new();
        nb.fit(&x, &y).unwrap();
        assert_eq!(nb.predict(&x).unwrap(), vec![0, 0, 1, 1]);
        assert_eq!(nb.score(&x, &y).unwrap(), 1.0);
    }
}
