use crate::traits::{check_2d, Transformer};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use zenuro_core::{Error, Result};
use zenuro_tensor::Tensor;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum ImputeStrategy {
    Mean,
    Median,
    MostFrequent,
    Constant(f64),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimpleImputer {
    pub strategy: ImputeStrategy,
    pub fill_values: Vec<f64>,
    pub fitted: bool,
}

impl SimpleImputer {
    pub fn new(strategy: ImputeStrategy) -> Self {
        Self {
            strategy,
            fill_values: Vec::new(),
            fitted: false,
        }
    }
}

impl Transformer for SimpleImputer {
    fn fit(&mut self, x: &Tensor) -> Result<()> {
        let (rows, cols) = check_2d(x)?;
        let data = x.as_slice();
        let mut fill_values = Vec::with_capacity(cols);

        for c in 0..cols {
            let mut valid: Vec<f64> = (0..rows)
                .map(|r| data[r * cols + c])
                .filter(|v| !v.is_nan())
                .collect();

            let fill = match self.strategy {
                ImputeStrategy::Constant(v) => v,
                ImputeStrategy::Mean => {
                    if valid.is_empty() {
                        return Err(Error::NumericalError(format!(
                            "column {c} has only NaN values"
                        )));
                    }
                    valid.iter().sum::<f64>() / (valid.len() as f64)
                }
                ImputeStrategy::Median => {
                    if valid.is_empty() {
                        return Err(Error::NumericalError(format!(
                            "column {c} has only NaN values"
                        )));
                    }
                    valid.sort_by(f64::total_cmp);
                    let mid = valid.len() / 2;
                    if valid.len() % 2 == 1 {
                        valid[mid]
                    } else {
                        0.5 * (valid[mid - 1] + valid[mid])
                    }
                }
                ImputeStrategy::MostFrequent => {
                    if valid.is_empty() {
                        return Err(Error::NumericalError(format!(
                            "column {c} has only NaN values"
                        )));
                    }
                    let mut counts: HashMap<u64, usize> = HashMap::new();
                    for &v in &valid {
                        *counts.entry(v.to_bits()).or_insert(0) += 1;
                    }
                    let best_bits = counts
                        .into_iter()
                        .max_by_key(|&(_, count)| count)
                        .map(|(bits, _)| bits)
                        .unwrap();
                    f64::from_bits(best_bits)
                }
            };
            fill_values.push(fill);
        }

        self.fill_values = fill_values;
        self.fitted = true;
        Ok(())
    }

    fn transform(&self, x: &Tensor) -> Result<Tensor> {
        if !self.fitted {
            return Err(Error::InvalidConfig("SimpleImputer is not fitted".into()));
        }
        let (rows, cols) = check_2d(x)?;
        if cols != self.fill_values.len() {
            return Err(Error::ShapeMismatch {
                expected: vec![rows, self.fill_values.len()],
                got: vec![rows, cols],
            });
        }
        let data = x.as_slice();
        let mut out = Vec::with_capacity(rows * cols);
        for r in 0..rows {
            for c in 0..cols {
                let v = data[r * cols + c];
                out.push(if v.is_nan() { self.fill_values[c] } else { v });
            }
        }
        Tensor::from_vec(out, &[rows, cols])?.on(x.device())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use zenuro_core::Device;

    #[test]
    fn simple_imputer_strategies() {
        let x = Tensor::from_vec(vec![1.0, 10.0, f64::NAN, 20.0, 3.0, 10.0], &[3, 2])
            .unwrap()
            .on(Device::Cpu)
            .unwrap();

        let mut mean_imp = SimpleImputer::new(ImputeStrategy::Mean);
        let filled = mean_imp.fit_transform(&x).unwrap();
        assert_eq!(filled.get(&[1, 0]).unwrap(), 2.0);

        let mut mf_imp = SimpleImputer::new(ImputeStrategy::MostFrequent);
        let x2 = Tensor::from_vec(vec![5.0, f64::NAN, 5.0, 9.0], &[4, 1])
            .unwrap()
            .on(Device::Cpu)
            .unwrap();
        let filled2 = mf_imp.fit_transform(&x2).unwrap();
        assert_eq!(filled2.get(&[1, 0]).unwrap(), 5.0);
    }
}
