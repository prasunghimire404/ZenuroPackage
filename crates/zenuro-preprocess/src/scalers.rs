use crate::traits::{check_2d, Transformer};
use serde::{Deserialize, Serialize};
use zenuro_core::{Error, Result};
use zenuro_tensor::Tensor;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct StandardScaler {
    pub means: Vec<f64>,
    pub stds: Vec<f64>,
    pub fitted: bool,
}

impl StandardScaler {
    pub fn new() -> Self {
        Self::default()
    }
}

impl Transformer for StandardScaler {
    fn fit(&mut self, x: &Tensor) -> Result<()> {
        let (rows, cols) = check_2d(x)?;
        let data = x.as_slice();
        let mut means = vec![0.0; cols];
        let mut stds = vec![0.0; cols];

        for c in 0..cols {
            let mut sum = 0.0;
            for r in 0..rows {
                sum += data[r * cols + c];
            }
            let mean = sum / (rows as f64);
            means[c] = mean;

            let mut var_sum = 0.0;
            for r in 0..rows {
                let d = data[r * cols + c] - mean;
                var_sum += d * d;
            }
            let std = (var_sum / (rows as f64)).sqrt();
            stds[c] = if std == 0.0 { 1.0 } else { std };
        }

        self.means = means;
        self.stds = stds;
        self.fitted = true;
        Ok(())
    }

    fn transform(&self, x: &Tensor) -> Result<Tensor> {
        if !self.fitted {
            return Err(Error::InvalidConfig("StandardScaler is not fitted".into()));
        }
        let (rows, cols) = check_2d(x)?;
        if cols != self.means.len() {
            return Err(Error::ShapeMismatch {
                expected: vec![rows, self.means.len()],
                got: vec![rows, cols],
            });
        }
        let data = x.as_slice();
        let mut out = Vec::with_capacity(rows * cols);
        for r in 0..rows {
            for c in 0..cols {
                out.push((data[r * cols + c] - self.means[c]) / self.stds[c]);
            }
        }
        Tensor::from_vec(out, &[rows, cols])?.on(x.device())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MinMaxScaler {
    pub mins: Vec<f64>,
    pub scales: Vec<f64>,
    pub feature_range: (f64, f64),
    pub fitted: bool,
}

impl Default for MinMaxScaler {
    fn default() -> Self {
        Self::new((0.0, 1.0))
    }
}

impl MinMaxScaler {
    pub fn new(feature_range: (f64, f64)) -> Self {
        Self {
            mins: Vec::new(),
            scales: Vec::new(),
            feature_range,
            fitted: false,
        }
    }
}

impl Transformer for MinMaxScaler {
    fn fit(&mut self, x: &Tensor) -> Result<()> {
        if self.feature_range.0 >= self.feature_range.1 {
            return Err(Error::InvalidConfig(
                "MinMaxScaler feature_range min must be < max".into(),
            ));
        }
        let (rows, cols) = check_2d(x)?;
        let data = x.as_slice();
        let mut mins = vec![0.0; cols];
        let mut scales = vec![0.0; cols];
        let target_span = self.feature_range.1 - self.feature_range.0;

        for c in 0..cols {
            let mut min_v = f64::INFINITY;
            let mut max_v = f64::NEG_INFINITY;
            for r in 0..rows {
                let v = data[r * cols + c];
                min_v = min_v.min(v);
                max_v = max_v.max(v);
            }
            mins[c] = min_v;
            let span = max_v - min_v;
            scales[c] = if span == 0.0 { 1.0 } else { target_span / span };
        }

        self.mins = mins;
        self.scales = scales;
        self.fitted = true;
        Ok(())
    }

    fn transform(&self, x: &Tensor) -> Result<Tensor> {
        if !self.fitted {
            return Err(Error::InvalidConfig("MinMaxScaler is not fitted".into()));
        }
        let (rows, cols) = check_2d(x)?;
        if cols != self.mins.len() {
            return Err(Error::ShapeMismatch {
                expected: vec![rows, self.mins.len()],
                got: vec![rows, cols],
            });
        }
        let data = x.as_slice();
        let mut out = Vec::with_capacity(rows * cols);
        for r in 0..rows {
            for c in 0..cols {
                let scaled =
                    self.feature_range.0 + (data[r * cols + c] - self.mins[c]) * self.scales[c];
                out.push(scaled);
            }
        }
        Tensor::from_vec(out, &[rows, cols])?.on(x.device())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use zenuro_core::{Device, Tolerance};

    #[test]
    fn standard_and_minmax_scalers() {
        let x = Tensor::from_vec(vec![0.0, 10.0, 2.0, 20.0, 4.0, 30.0], &[3, 2])
            .unwrap()
            .on(Device::Cpu)
            .unwrap();

        let mut std_scaler = StandardScaler::new();
        let z = std_scaler.fit_transform(&x).unwrap();
        let tol = Tolerance::F64_DEFAULT;
        assert!(tol.is_close(z.mean(0, false).unwrap().as_slice()[0], 0.0));
        assert!(tol.is_close(z.mean(0, false).unwrap().as_slice()[1], 0.0));

        let mut mm = MinMaxScaler::new((0.0, 1.0));
        let s = mm.fit_transform(&x).unwrap();
        assert!(tol.is_close(s.get(&[0, 0]).unwrap(), 0.0));
        assert!(tol.is_close(s.get(&[1, 0]).unwrap(), 0.5));
        assert!(tol.is_close(s.get(&[2, 0]).unwrap(), 1.0));
    }
}
